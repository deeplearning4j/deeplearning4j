# ADR 0065: Memory management

## Status

Mixed; each area below states its own. Implemented: the CUDA async pool, multi-stage device failover,
device-aware workspaces, the buffer reuse cache, the GC pressure rules, the shape buffer trie and the padded
buffers. Proposed: the device transfer framework (ADR 0090) and offset centralization (ADR 0028), which records
no implementation progress. Accepted: the thread-local cast cache fix (ADR 0083).

This ADR states the idea, how it is implemented and the main decision of each area. The detail is in the developer
reference, [`docs/memory/`](../docs/memory/README.md). Consolidated 2026-12-11 from 11 former ADRs; the originals
are in git history (`git show "aafc8b26e8:ADRs/<original file name>"`).

## Context

Free memory misleads placement, because pool reservations lower the reported free memory without consuming it.
Direct `cudaMalloc` and `cudaFree` calls cost 100 to 1000 microseconds each, fragment the driver free list and have
no multi-GPU fallback. CUDA graph replay bakes device addresses into captured graphs, which forces host-staged
copies where peer-to-peer (P2P) access is missing. Autoregressive decode of vision-language models (VLM) discards
many intermediates per step, while GC (garbage collection) ran on timers and retries. A thread-local cast cache
leaked about 250 MB per decode step, and shape information sat in an object-heavy cache. The arm_compute (Arm
Compute Library) wrapper needs buffers padded on their last two dimensions, which strides alone cannot express.

## Decision: the idea

1. **Device placement uses total memory, and the pool sits on the async CUDA allocator.** Placement picks the device
   with the largest total global memory, not the most free memory. Each device has a pool on `cudaMallocAsync` and
   `cudaFreeAsync`, and a failed pool allocation goes to failover, never to `cudaMalloc`. (ADR-0065, ADR-0060)
2. **Allocation failure walks staged failover, and non-P2P GPUs stay candidates.** The stages are a soft limit check,
   trimming, peer GPUs, non-P2P GPUs, pinned host memory and then out-of-memory (OOM). Non-P2P GPUs are never skipped,
   because unified virtual addressing (UVA) migrates their pages correctly. (ADR-0065, ADR-0060)
3. **Device transfer is pinned, traced and checked before migration.** Buffers used by captured graphs cannot migrate
   while frozen, and transfers are recorded for diagnosis. This framework is proposed. (ADR-0090)
4. **Workspaces are device-aware and scoped.** A workspace tracks coherence across devices, has per-device transfer and
   selection policies, and releases its arrays when its scope exits, including on an exception. (ADR-0086, ADR-0024b)
5. **Buffers are reused, and the reuse cache is bounded.** The cache indexes arrays by element count, evicts by least
   recently used (LRU) order and caps itself at a fraction of total memory. Release is gated on `isConstant()`, never
   on `closeable()`. (ADR-0063)
6. **GC runs under heap pressure, not on a timer.** `gcIfHeapPressured()` calls `System.gc()` only when heap use is
   high, and the deallocator timer is suspended during DynamicShapePlan (DSP) execution. (ADR-0070)
7. **A thread-local cache that keeps its contents writes by index.** Cast sites overwrite the slot at the reset index
   instead of appending, so the cache is capped at the largest number of casts in one matmul. (ADR-0083)
8. **Shape information is held in one trie, and padding is stored, not recovered.** `DirectShapeTrie` stores shape
   buffers directly. Padded buffers keep their padding and validate their strides. Moving offset information into
   `NDArray` is proposed. (ADR-0033, ADR-0003b, ADR-0028)

## How it is implemented

| Piece | What it is | Where |
|---|---|---|
| CUDA async pool | `CudaMemoryPool`: per-device pool, failover, stream-aware trimming | `libnd4j/include/memory/cuda/CudaMemoryPool.h`, `libnd4j/include/memory/cuda/CudaMemoryPool.cu` |
| Soft limits | CPU and CUDA soft limits, set by `SD_CPU_SOFT_LIMIT_PERCENT` and `SD_CUDA_SOFT_LIMIT_PERCENT` | `libnd4j/include/memory/MemoryCounter.h`, `libnd4j/include/legacy/NativeOps.h`, `libnd4j/include/system/Environment.h` |
| Device transfer | `DevicePinningManager`, `TransferSubsystem`, `ReplicaLeakDetector`, `PointerStabilityGuard` (ADR 0090, proposed) | nd4j-api |
| Workspaces | `NativeMultiBackendWorkspace`, `DeviceAwareWorkspaceConfiguration`, `WorkspaceConfiguration` | nd4j-api |
| Buffer reuse | `ArrayCacheMemoryMgr` | nd4j-api |
| GC pressure | `DeallocatorService` and `LowMemoryReclaim` | nd4j-api |
| Cast cache | Thread-local caches `tl_castCacheA` and `tl_castCacheB` | `libnd4j/include/helpers/cuda/MmulHelper.cu` |
| Shape trie | `DirectShapeTrie` | `libnd4j/include/helpers/DirectShapeTrie.h`, `libnd4j/include/helpers/impl/DirectShapeTrie.cpp` |
| Padded buffers | `ShapeDescriptor`, `NDArrayFactory`, flag `ARRAY_HAS_PADDED_BUFFER` | `libnd4j/include/array/ShapeDescriptor.h`, `libnd4j/include/array/NDArrayFactory.h` |

## The areas

### 1. Device memory: multi-GPU memory, the CUDA async pool, device transfer

Former ADRs: 0065, 0060, 0090. Detail: [README.md](../docs/memory/README.md).

- ADR-0065 (multi-GPU memory) chooses devices by total memory and fails over in stages. A CPU soft limit throws before
  the operating system's out-of-memory killer can act. The compute budget for non-P2P GPUs is 0% by default, because
  each access is host-staged and about 100 times slower.
- ADR-0060 (CUDA async pool) keeps a per-device pool on `cudaMallocAsync` and `cudaFreeAsync` (CUDA 11.2 and later).
  Trimming syncs only the streams that freed memory, because a device-wide sync would block compute streams.
- ADR-0090 (device transfer) proposes five parts: per-variable device pinning, transfer diagnostics, replica leak
  detection, pointer stability checks and plan recreation as the last priority.

State: ADR-0065 and ADR-0060 are implemented (source status). ADR-0090 is proposed. The source lists new and modified
files for it but does not state that they exist, and its integration into `DynamicShapePlanExecutor` is open work.

### 2. Workspaces, buffer reuse, GC pressure, cast cache

Former ADRs: 0086, 0024b, 0063, 0070, 0083. Detail: [README.md](../docs/memory/README.md).

- ADR-0086 (multi-backend workspace) adds a device layer, a coherence protocol with exclusive, modified, shared and
  invalid states, and a native C++ core behind opaque Java bindings to the ADR-0024 workspace. The source does not
  reconcile its `MOST_FREE_MEMORY` device policy with the total-memory rule of ADR-0065.
- ADR-0024b (workspaces) scopes ring buffers to a Java try-with-resources block, so the arrays are released when the
  block exits, with or without an exception.
- ADR-0063 (buffer reuse) replaces a global lock and a linear scan with a capacity-indexed `TreeMap`, LRU eviction and
  a release gate on `isConstant()`. The source reports a 70 to 85% cache hit rate and about 20% lower peak GPU memory.
- ADR-0070 (GC pressure) runs `System.gc()` only when heap use passes 0.75 of the maximum heap, in place of the retry
  and timer collections.
- ADR-0083 (cast cache) fixes a leak of about 250 MB per decode step on SmolDocling (RTX 4090), which came from
  appending entries on every matmul.

State: ADR-0086, ADR-0024b, ADR-0063 and ADR-0070 are implemented (source status). ADR-0083 is accepted, and the source
describes its changes as made.

### 3. Shape buffer trie, offset centralization, padded buffers

Former ADRs: 0033, 0028, 0003b. Detail: [README.md](../docs/memory/README.md).

- ADR-0033 (shape buffer trie) replaces an unordered map of `ShapeDescriptor` objects with `DirectShapeTrie`, which
  stores shape buffers directly and uses striped locks. Its lookup is O(n) in the shape length.
- ADR-0028 (offset centralization) would keep all offset information in `NDArray` and pass an `OpaqueNDArray`, a C++
  alias for `NDArray*`, across Java-to-C++ calls. The source does not record implementation progress.
- ADR-0003b (padded buffers) gives the Arm Compute Library wrapper padded buffers with validated strides. The padding
  is stored, because offsets cannot be reliably recovered. Whether the wrapper configures on every run or before
  allocation is open.

State: ADR-0033 and ADR-0003b are implemented (source status). ADR-0028 is proposed, and the source does not record
implementation progress.

## Related ADRs

ADR 0061 (the DSP execution engine, whose buffer coloring and pooling sit on top of this area), ADR 0051 (lifecycle
tracking and sanitizers), and ADR 0096 (KV cache memory for LLM decode).
