# Native op contracts developer reference: string storage and movement, CPU parallel loops

This file is detail for [ADR 0131](../../ADRs/0131%20-%20Native%20op%20contracts.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0198 | String storage is dense C at offset 0 | Proposed (2026-11-27). |
| ADR-0199 | String movement through one mapped write | Accepted (2026-11-27). |
| ADR-0171 | CPU parallel loops on the shared worker pool | Implemented in the working tree on CPU (2026-11-12; not committed). |

## String storage is dense C at offset 0 (ADR-0198)

**Former status:** Proposed (2026-11-27). Unit 2b of the string-movement cleanup, after unit 1 (fresh
allocation and copies) and unit 2 (no string view claims from permute, transpose or strided_slice).

Native code reads string header slot i as C-order element i and ignores strides and offset, yet Java views
and 'f' string arrays carried strides. Views then read the parent's elements, and 'f' string reshapes
aliased or misread storage. The decision: string storage is dense 'c' at offset 0, and slot i = C index
i = memory position i.

### Writers and readers (ADR-0198)

Every string writer stores dense 'c' strides: `Shape.allocationShapeInfo` (the funnel for descriptor
allocation), the `createFromDescriptor` and `create(Collection<String>, ...)` factories, `Nd4j.createFromFlatArray`,
and native constructors 2, 3, 4 and 7 (`NDArray.hXX`). Java `getString(i)` maps i through the array's offset
and strides (`BaseNDArray.stringSlot`). `dup()` returns a dense 'c' copy.

### Native admission (ADR-0198)

`stringLayoutRejection` requires offset 0 and dense 'c' strides for every string layout, flagged or not. A
Java view at an offset or in other strides that reaches a native op is refused, never read; copy it with
`dup()`. This closes the hole that admitted an unflagged dense-'f' layout and read it untransposed. An 'f'
order request keeps every value and changes only stride metadata. An 'f' reshape stays a full 'f' traversal
written into dense 'c' storage.

**Consequences:** Java string views read exactly in every UTF dtype. Unit 2c: `toFlatArray` serializes a
string array from its dense copy whenever storage is not the array's own, because `isView()` was false for
strings before 2c.
**Implementation state:** Proposed. The source records no completion. Witness: `StringViewStorageContractTest`.

## String movement through one mapped write (ADR-0199)

**Former status:** Accepted (2026-11-27). Relies on ADR-0198 (dense 'c' storage) and ADR-0128 (scatter and
gather index semantics).

Each string-moving op had its own copy loop, and most other movement ops refused strings.

### Decisions 1 to 6 (ADR-0199)

1. One primitive: `strings::writeMapped` (`helpers/StringMovement.h`) writes a string output once from an
   index map. No op has a copy loop of its own. An out-of-range source yields the fill string (empty by
   default).
2. Maps are pure C-index arithmetic (`cCoordsOf` / `cIndexOf`) over live shapes; nothing is baked into a
   compiled artifact.
3. Coherence is `NDArray::preparePrimaryUse` / `registerPrimaryUse` only. No op or helper calls syncToHost,
   syncToDevice or tick*.
4. A source sharing the output's storage is read from a snapshot taken before the write.
5. Operands are re-encoded into the output's string dtype. Strings and numbers never convert into each other;
   a mix is refused by name.
6. Every map entry is validated before the write, so a refused call leaves the output untouched.

### Refusals and index semantics (ADR-0199)

Strings have no arithmetic. `scatter_update` op codes 0 to 5 are refused by name; op code 6 (assign) moves
strings. A numeric `pad` value is refused for string input. `scatter_nd` refuses two entries that name one
slice. `Where` refuses a string condition. Out-of-range `gather` indices yield the empty string, or are
refused under `checkIndices`. Scatter entries apply in ascending order, so the last entry wins. String
branches read indices on the host only because a string op is never captured; numeric `checkIndices` must
validate on the device.

### unique (ADR-0199)

Order is first occurrence over C-order elements; strings are equal when their stored code units are equal.
`helpers/impl/unique.cpp` uses one prepare/register window instead of per-element `p()`, which synchronizes
every element. String movement is host work on every chip; no compiled emitter sees a string.

**Implementation state:** Units 3 and 4 are decided, witnessed by `StringMovementP2Test` and `StringMovementP3Test`.
**Open work:** Unit 5. DSP declines a whole plan for a string external input but not for a string
intermediate, and a captured host op does not re-run on replay. A string-I/O op must become a host boundary
in the segmenter, run on every execution and never inside a capture segment. Acceptance: a SameDiff string
gather fed by numeric indices returns new strings on a second run under DSP.

## CPU parallel loops on the shared worker pool (ADR-0171)

**Former status:** Implemented in the working tree on CPU (not committed). Extends ADR-0155 Section 5. Vulkan
and TPU compile the same sources but are not rebuilt or tested with this change.

CPU libnd4j ran libgomp's OpenMP team and `samediff::ThreadPool` side by side, and 27 files opened OpenMP
regions outside `samediff::Threads`. libgomp workers spin after a region, so a team as large as the machine
loses a member to any other runnable thread and then waits a scheduler quantum. `GOMP_SPINCOUNT` set in
`CoreConfig::initFromEnvironment` never took effect, because JavaCPP loads libgomp first; only an environment
variable set before JVM start worked. The requirement is CPU threading that performs with no environment
variable.

### One worker set (ADR-0171 decisions 1 and 2)

`samediff::Threads` runs on `samediff::ThreadPool` on every backend and opens no OpenMP region. No libnd4j
source opens an OpenMP parallel region or task. `omp simd` stays. `runChunks` (`Threads.cpp`) runs a
`parallel_*` call's chunks on the caller plus the workers lent at that moment; members claim the next chunk,
and an exception from a body is rethrown on the caller.

### Lending budget, team limit and idle sleep (ADR-0171 decisions 3 to 5)

`ThreadPool::tryAcquireTeam(members, workers)` lends at most `teamLimit() - 1` workers across all calls in
flight and never blocks; a call gets what is left, down to none. oneDNN borrows through the same call. The
limit starts at `Environment::maxThreads`; `setOmpNumThreads(n)` sets it process-wide, and the Java backend
sets `cores / chips` in `NativeOpsHolder.initOps`. Pool workers block on a condition variable; nothing spins
and nothing on this path reads or sets an environment variable.

### Chunk counts (ADR-0171 decision 6)

Code that sized chunks from `omp_get_max_threads()` reads `Environment::maxMasterThreads`.

**Consequences:** Earlier CPU timings are not comparable. A woken worker costs about 2 microseconds more than a
spinning team; spinning would bring back the failure described above.
**Implementation state:** Implemented on CPU. The DSP regression gate passed on CUDA build 6, which contains it.
**Open work:** Vulkan and TPU need a rebuild and test. Under MKL on libgomp, MKL's own OpenMP regions still use
a wait policy the process cannot set; `mkl_set_threading_layer` can select a sequential or TBB layer. Four
unused static members of `execution/Threads.h` await the next header batch.
**Rejected alternatives:** Spinning OpenMP workers, or tuning `GOMP_SPINCOUNT` or `OMP_WAIT_POLICY` inside the process.
