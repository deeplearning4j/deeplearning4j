# Memory management developer reference

Detail for [ADR 0065](../../ADRs/0065%20-%20Memory%20management.md). Read the ADR first: it states the idea, the main decisions and how they are
implemented. These files hold what a developer needs when working inside the area: the rules and invariants,
the contracts, the named types and files, the per-case decisions, the implementation state and the open work.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0065 | Multi-GPU Memory Management | Implemented |
| ADR-0060 | CUDA Async Memory Pool | Implemented |
| ADR-0090 | Device Transfer Management Framework | Proposed |
| ADR-0086 | Multi-Backend Workspace System | Implemented |
| ADR-0024b | Workspaces | Implemented |
| ADR-0063 | ArrayCacheMemoryMgr Buffer Reuse | Implemented |
| ADR-0070 | GC Pressure Optimization | Implemented |
| ADR-0083 | Thread-Local Cast Cache Leak Prevention | Accepted |
| ADR-0033 | Shape Buffer Trie Implementation | Implemented |
| ADR-0028 | Refactor nd4j to Centralize Offset Storage and Introduce OpaqueNDArray | Proposed |
| ADR-0003b | Libnd4j NdArray padded buffers, strides for Arm_Compute Library wrapper | Implemented |

## Multi-GPU Memory Management (ADR-0065)

**Former status:** Implemented. Proposed by Adam Gibson, January 2025.

Free memory misleads placement, because pool reservations lower reported free memory without consuming
it. The decision: total-memory device selection, multi-stage OOM failover, stream-safe cross-device
migration and a P2P-aware compute budget.

### Device selection (ADR-0065 Device Selection Strategy)

`selectBestGpu()` picks the device with the largest `getTotalGlobalMem()`, not the most free memory.

### Multi-stage failover

On `CudaMemoryPool::allocate()` failure: Stage 0 is a proactive soft limit (`cudaMemGetInfo` usage at or
above the threshold goes straight to `allocateFailover()`). Stage 1 is `trimPool(currentDevice)` and retry.
Stage 2 is peer-accessible GPUs and Stage 3 is non-P2P GPUs, each sorted by free memory. Stage 4 is
`cudaMallocHost` pinned host memory. Stage 5 raises OOM.

- NEVER skip non-P2P GPUs in failover. `cudaMallocManaged` gives correct UVA page migration, and blocking
  them causes OOM while they have free memory.
- `allocateFailover()` stores `actualMigrateDevice` in the DataBuffer, so `migrate()` and `free()` target the
  device that holds the memory.

### Compute budget and replication

- The non-P2P compute budget is 0% by default, because each access is host-staged (about 100x slower). A 30%
  budget caused emergency reclaim cycles. Non-P2P GPUs remain overflow memory. The override
  `-Dnd4j.dsp.nonP2pBudgetFraction=0.3` is not recommended.
- `CudaAffinityManager.replicateToDevice()` `dup()`s a view on its source device and must `close()` the
  intermediate. GC cleanup is broken, and the close prevents about 30 MB/step VLM KV-cache leaks.
- `CudaMemoryPool::free()` restores the caller's device after `cudaFreeAsync`. Otherwise failover frees hit
  the wrong pool.
- `ContextBuffers::initialize()` calls `trimPool(currentDevice)` before allocating.

### CPU soft limit

`DataBuffer::allocatePrimary()` calls `MemoryCounter::validateSoftLimit()` before the hard limit. It compares
usage with `MemAvailable` from `/proc/meminfo`, because `aligned_alloc`/`new[]` otherwise trigger the OS OOM
killer. A breach throws `allocation_exception`. Set by `SD_CPU_SOFT_LIMIT_PERCENT`,
`Environment::setCpuSoftLimitPercent(int)` or `NativeOps::setMemoryPoolSoftLimitPercent(int)`.

**Implementation state:** Implemented (source status).
**Open work:** Per-device pool statistics can hide pressure when allocations span devices.
**Rejected alternatives:** Most-free-memory device selection. A 30% non-P2P compute budget.

## CUDA Async Memory Pool (ADR-0060)

**Former status:** Implemented. Proposed by Adam Gibson, January 2025.

`cudaMalloc`/`cudaFree` costs 100 to 1000 microseconds per call, fragments the driver free list, cannot reuse
memory across streams and has no multi-GPU fallback. The decision is a per-device pool on
`cudaMallocAsync`/`cudaFreeAsync` (CUDA 11.2+) with multi-device failover and stream-aware trimming.

### Pool allocation

When `cudaMallocAsync` fails, `CudaMemoryPool::allocate()` must never fall back to `cudaMalloc`, because that
bypasses `poolUsed` and `poolReserved`. Every failure goes to `allocateFailover()`.

### Proactive soft limit (CUDA)

When `softLimitPercent_` is above 0, `allocate()` checks `cudaMemGetInfo` and fails over before
`cudaMallocAsync` fails. The driver query is used because `poolReserved` counts reusable blocks. The check is
one level deep: the allocation proceeds on the failover device even if it is over the limit. Set by
`SD_CUDA_SOFT_LIMIT_PERCENT`, `Environment::setCudaSoftLimitPercent(int)` or
`NativeOps::setMemoryPoolSoftLimitPercent(int)`.

### Stream-aware trimming and statistics

- `free()` records the stream in `dirtyFreeStreams_[device]`. `trimPool()` syncs only those streams before
  `cudaMemPoolTrimTo(pool, 0)`. A device-wide sync would block compute streams.
- `poolUsed` is live bytes and `poolReserved` is the driver reservation. Low `cudaMemGetInfo` free memory does
  not mean OOM, so device selection must use pool statistics.
- `cudaMemPoolAttrReleaseThreshold` is 75% of device memory.

**Implementation state:** Implemented (source status).
**Open work:** Memory freed on one stream is reused only on that stream; Java and C++ paths must use
consistent streams ("must be addressed", source wording).
**Rejected alternatives:** Falling back to `cudaMalloc` on failure. The source says CUDA below 11.2 "must fall
back to direct allocation" and does not reconcile this with the rule above.

## Device Transfer Management Framework (ADR-0090)

**Former status:** Proposed (dated 2026-04-03, ND4J Team).

CUDA graph replay bakes GPU addresses into captured graphs, so buffers are pinned through `_frozenRefCount`
in `DataBuffer`, which forces host-staged copies on non-P2P setups. The decision is five parts, P1 to P5.

### P1 Per-variable device pinning

`DevicePinPolicy` (`STICKY`, `FOLLOW_THREAD`, `EXPLICIT`) is resolved by `DevicePinningManager`. Migration is
blocked while `_frozenRefCount > 0`.

### P2 Transfer diagnostics

`TransferSubsystem` keeps a ring buffer of 4096 events and costs one boolean check when disabled. C++
`DSP_DIAG` covers H2D, D2H and D2D transfers.

### P3 Replica leak detection and P4 pointer stability

`ReplicaLeakDetector` integrates with `LeakDetector`. Buffer addresses are tracked across capture and replay,
and `PointerStabilityGuard.isFrozen()` is checked before any migration.

### P5 Plan recreation (last priority)

Memory pressure on the execution device triggers plan recreation on a new device distribution and clears
replica caches.

### Switches

Opt-in through `-Dnd4j.device.transfer.tracking`, `-Dnd4j.device.pinning.enabled`,
`-Dnd4j.device.replica.leak.detection` and `-Dnd4j.device.pointerStability.check` (each `=true`). C++
diagnostics use `-Dnd4j.dsp.diagnostics=TRANSFER`.

**Implementation state:** Proposed. The source lists new and modified files but does not state that they exist.
**Open work:** Integration into `DynamicShapePlanExecutor` is required for full benefit.

## Multi-Backend Workspace System (ADR-0086)

**Former status:** Implemented. Proposed by Adam Gibson, 31 Dec 2024.

The ADR-0024 workspace reuses memory within one device but lacks multi-device tracking, coherence and
device-aware policies. The decision adds a device abstraction layer, an MSI-like coherence protocol,
per-device policies, a native C++ core behind opaque Java bindings, and `Cleaner`-based cleanup.

### Coherence states

`EXCLUSIVE` and `MODIFIED` are readable and writable. `SHARED` is read-only. `INVALID` is neither. The source
labels transitions only in its diagram, for example `write` (SHARED to MODIFIED) and `invalidate()`.

### Policies

- `DeviceAwareWorkspaceConfiguration` extends `WorkspaceConfiguration` with `transferPolicy` (`ON_DEMAND`,
  `EAGER`, `NONE`; under `NONE`, wrong-device access fails) and `deviceSelectionPolicy` (`FIRST_AVAILABLE`,
  `MOST_FREE_MEMORY`, `ROUND_ROBIN`, `EXPLICIT`). The source does not reconcile `MOST_FREE_MEMORY` with the
  total-memory rule of ADR-0065.
- C++ `DeviceType`: `CPU = 0`, `CUDA_GPU = 1`, `ROCM_GPU = 2`, `TPU = 3`, `UNKNOWN = 99`.

### Lifetime

Workspaces are released by explicit destroy, scope exit, `destroyAllWorkspacesForCurrentThread()`, or a `Cleaner`
in `NativeMultiBackendWorkspace` when unreachable. The source states that all operations are thread-safe.

**Implementation state:** Implemented (source status). Stated costs: coherence metadata and cross-device transfer latency.

## Workspaces (ADR-0024b)

**Former status:** Implemented.

Neural network allocations are cyclic, so workloads repeatedly allocate the same ndarrays. The decision is a
workspace: ring buffers in a namespace-like scope, used with Java try-with-resources so that the workspace and its
arrays are released when the block exits, with or without an exception.

### Workspace configuration

`WorkspaceConfiguration` sets `initialSize` (the workspace expands past it), `maxSize` (expansion past it throws),
`overallocationLimit`, `policyAllocation`, `policyLearning`, `policyMirroring`, `policySpill`, `tempBlockSize`,
`useCycleDetector`, `workspaceMode`, `helperAllowFallback` and `helperMinSize`.

### Tracked memory and leak causes

The workspace tracks allocated, external, unreferenced, workspace and gradient memory. Leaks come from unclosed workspaces (including on exception paths), overlong use, held references, too many
workspaces or a wrong configuration.

**Implementation state:** Implemented.

## ArrayCacheMemoryMgr Buffer Reuse (ADR-0063)

**Former status:** Implemented.

Autoregressive VLM (vision-language model) decode discards many intermediates per step, each needing a fresh GPU
allocation without reuse. The original `ArrayCacheMemoryMgr` had a global lock, a linear-scan lookup, a growth-factor
leak and no size-based eviction. The decision rewrites it around a
capacity-indexed `TreeMap`, LRU (least recently used) eviction and a closeable gate fix.

### Capacity index and eviction

The index is `Map<DataType, TreeMap<Long, Deque<INDArray>>>`, keyed by element count; `ceilingEntry(requiredElements)`
gives O(log n) lookup. A cached buffer is used only if it has at most `largerArrayMaxMultiple` (default 2.0) times the
required elements. `lruMap` is a `LinkedHashMap` with identity keys. `maxMemFrac` (default 0.25) caps the cache as a
fraction of total memory; when over budget, arrays above `PER_SLOT_EVICTION_THRESHOLD` (64 KB) are evicted first.

### Closeable gate fix (rule)

The growth factor (default 1.05) made buffers longer than their array. `BaseNDArray.closeable()` returned false for
them, so DSP (DynamicShapePlan) release paths gated on it never freed them. DSP output slots now allocate via
`Nd4j.create(dt, shape)`, DSP release paths gate on `isConstant()`, and `closeable()` checks
`length() < data.length()` instead of `isView()`.

**Rule:** Buffer release must never be gated on `closeable()`; use `isConstant()`.

**Implementation state:** Implemented. Reported effects: a 70-85% cache hit rate and about 20% lower peak GPU memory.

## GC Pressure Optimization (ADR-0070)

**Former status:** Implemented.

ND4J frees off-heap memory through JavaCPP `Pointer` objects, with GC as the safety net. Under VLM inference,
`System.gc()` retries in `OpaqueDataBuffer` (`MAX_TRIES=5`) and a `DeallocatorService` timer that collected every
100 ms when idle produced 11,800 Full GCs in one 256-token run. The decision runs GC only under memory pressure and
suppresses it during DSP execution.

### Heap-pressure GC

`gcIfHeapPressured()` calls `System.gc()` only when used heap over max heap exceeds `HEAP_PRESSURE_THRESHOLD`
(default 0.75). It replaces the retry and timer GCs.

### DeallocatorService timer (rule)

**Rule: the window times the check, never the queue.** The timer thread (thread 0) blocks on its reference queue with
a one-second wake-up and runs the heap-pressure check once `autoGcWindow` (default 5000 ms) has passed since its last
check. It must not sleep for the window while the queue is empty. A `Integer.MAX_VALUE` window parked the thread for
about 25 days.

Supersedes: the `System.gc()` every 100 ms when the queue is empty.

### DSP suppression and close semantics

During DSP execution the window is `Integer.MAX_VALUE`, restored in a `finally` block, because DSP frees intermediates
on its liveness schedule. `setCloseable(false)` poisons a buffer with `setConstant(true)`; `setCloseable(true)` reverses
it. Costs: delayed native cleanup on non-DSP paths; arrays that escape close tracking leak during DSP.

### Shutdown flag

A shutdown hook sets `shutdownInProgress`; while it is set, the deallocation loop skips native free.

### Native memory pressure reclaim (amendment)

`LowMemoryReclaim` adds a trigger at `NativePlanCacheOwner.create`, once per graph, when under a quarter of device
memory is free or past three quarters of JavaCPP's `maxPhysicalBytes`. It runs `System.gc()` and
`DeallocatorService.flushCollectedReferences()`, one thread at a time, with the wait doubling up to one minute.

**Implementation state:** Implemented; the source gives no separate status for the amendment.

## Thread-Local Cast Cache Leak Prevention (ADR-0083)

**Former status:** Accepted.

`MmulHelper.cu` keeps thread-local cast caches `tl_castCacheA` and `tl_castCacheB`. `resetCastCacheIndices()` reset only
the index while each cast appended with `push_back()`, so each matmul added up to two entries (about 1.2 MB each). On
SmolDocling (RTX 4090) this leaked about 250 MB per decode step, exhausting 24 GB at about 100 tokens. Four call sites
had the pattern.

### Indexed overwrite

Cast sites assign at the index from `resetCastCacheIndices()`. An existing slot is overwritten, releasing its
`NDArray` by RAII; the vector grows only when the index reaches its size, so the cache is capped at the largest number
of casts in one matmul.

**Rule:** A thread-local cache with reset-index-but-keep-contents semantics must use indexed assignment, not `push_back`.

### Related changes

- `CudaGraphHandle::AutoFreeOnLaunch` defaults to `true`.
- `CudaExecutioner::selectTargetDevice` delegates to `DeviceMemoryManager::selectTargetDevice`, the single source of
  truth for memory-pressure routing.
- `InferenceSession` closes cast placeholder copies after DSP execution.

**Implementation state:** Accepted per the status line; the source describes these changes as made. After the fix,
nvidia-smi shows 0 MB growth per step.

## Shape Buffer Trie Implementation (ADR-0033)

**Former status:** Implemented.

Shape information is computed several times per operation and was cached in an unordered map of `ShapeDescriptor`
objects, which were extra allocations. The decision replaces that cache with a shape buffer trie, `DirectShapeTrie`,
that stores shape buffers directly.

### Trie structure and thread safety

Each node holds a shape buffer pointer, child pointers and a reference count. Shape values form sequential paths, so
shapes with a common prefix share nodes. Striped locking uses `mutable std::array<MUTEX_TYPE, NUM_STRIPES> _mutexes;`.

### API

`lookupBuffer(const sd::LongType* shape, int length)`, `registerBuffer(const sd::LongType* shape, int length)` and
`decrementRef(const sd::LongType* buffer)`; `createBuffer(int length)` and `deleteBuffer` manage memory.

**Implementation state:** Implemented. Lookup is O(n) in shape length. Costs: manual memory and reference-count
management, trie overhead, and a fixed stripe count that limits parallelism.

**Rejected alternatives:** a hash table (the previous approach), a single global mutex, per-node locking, and a
lock-free design.

## Refactor nd4j to Centralize Offset Storage and Introduce OpaqueNDArray (ADR-0028)

**Former status:** Proposed.

Offsets are stored in several places, including opaque and data buffers, and Java-to-C++ calls unpack NDArray
components by hand. The proposal moves all offset information into `NDArray` objects and adds `OpaqueNDArray`, a C++
alias for `NDArray*` that the Java-C++ interop passes instead.

```
typedef NDArray* OpaqueNDArray;
void someOperation(OpaqueNDArray array);   // offset read as array->offset()
```

**Implementation state:** Proposed; the source does not record implementation progress.

**Open work:** the source's 13 action items, including a guide, unit tests, coding standards, a pilot, before-and-after
benchmarks, a static analysis tool and a migration guide.

## Libnd4j NdArray padded buffers, strides for Arm_Compute Library wrapper (ADR-0003b)

**Former status:** Implemented.

The arm_compute (Arm Compute Library) wrapper needs buffers padded on the last two dimensions for
  vector loads and stores. NdArray strides cannot express this without manual special cases, so the
  decision adds a generic padded buffer with validated strides.

### Padded buffer contract (ADR-0003b decision)
- Helpers check `strides[index-1] >= strides[index] * shapes[index]`. A padded buffer takes
  `paddings[rank]` (total padding) and `paddingOffsets[rank]` (offset of the first element).
  Strides are computed for the padded shape; the original shape is kept.
- Padded buffers follow the strict rule `strides[index-1] == strides[index] * shapes[index]`;
  paddings derive from it and the allocation size.
- Padding is stored, not recovered: offsets cannot be reliably recovered from offset and full shape.
- `ShapeDescriptor::validate()` checks strides; `allocLength()` gives the minimal buffer size;
  `paddedBufferDescriptor(..)` describes a padded buffer. `NDArrayFactory` uses them and flags padded
  arrays with `ARRAY_HAS_PADDED_BUFFER`.

### arm_compute tensor padding (ADR-0003b technical notes)
- `stride_y = (left + shape[0] + right) * stride_x`; `stride_z = (top + shape[1] + bottom) * stride_y`;
  first-element offset `left * stride_x + top * stride_y`.

### Wrapper options (ADR-0003b proposal)
- A padding change during configure forces copies of the input and output into new arm_tensor
  buffers.
- Option A: auto padding, configure on every run, more memory for small arrays. Option B: accurate
  padding, configure before allocation, which needs a study of the graph, DeclarableOps and NdArray
  lifecycle.

**Implementation state:** Implemented per the status line; the wrapper option is not stated.
**Open work:** Choose option A or B; tests not run against subArray may break; new tests are required.
**Rejected alternatives:** Exposing padding to users, which costs memory and performance.

## Keeping this current

A change to a rule goes in the section that states it. State the current rule, not the history. A change to
the idea or to a main decision also goes in the ADR. When a code comment cites a decision, cite a heading
that exists here or in the ADR.

## Legacy anchor index

No anchor of these former ADRs is cited from source code.
