# ADR 0126: Random state in SameDiff execution

## Status

Accepted (2026-10-02). Amended 2026-10-03: the generator is Philox4x32-10 (see The
generator). Amended 2026-10-14: random slots stay inside CUDA graph capture, and the
generator is bound instead of copied in and out (see One generator per thread and Random
slots under capture). This supersedes the 2026-10-02 amendment to ADR 0089, which kept
random slots out of capture. Amended 2026-10-25: the NVRTC and PTX compiled lanes bind
and advance the lease the same way Triton does (see Seeds and the ADR-0141
2026-10-25 w6-rng-sampler entry for the admission/build detail). PERMUTATION
(`random_shuffle`) is a program of the random-generation family
(`RandomFamilyProgram::PERMUTATION`, see Shuffle permutation program on the generated
lanes). A compiled lane admits it, or declines it with the carried-region reason so the op
runs native, by the same walk that builds it; CHOICE is admitted and built through the
shared schedule contract. No compiled lane keeps a permutation driver of its own: the
stages that draw, swap and gather are the central program's, over the lane's own scratch
(a streamed lane) or its own carried tensors (a whole-space lane), and native CPU and CUDA
keep their own driver, `NativePermutationLane`.

`kernelspec::PermutationTemplates.h` expresses the plan math (offset, units, unitOffset,
unitLength, unitFirst, unitDraw) once, as `Lane`-templated free functions
(`permutationOffset`, `permutationUnits`, `permutationUnitOffset`, `permutationUnitLength`,
`permutationUnitFirst`, `permutationUnitDraw`). Every consumer walks those functions with its
own lane: `PermutationScalarLane` for `PermutationPlan`'s own `SD_HOST_DEVICE` accessors
(defined out of line, after the templates, following `RandomGenerator.h`'s own
`ClassName::method` convention), `NativePermutationLane` for native CPU and CUDA through
`emitPermutationUnit`, and the central program's `PermutationWalkLane` (streamed lanes) and
`PermutationTensorLane` (whole-space lanes), both in `RandomStageHooks.h`, through
`emitPermutationSlice`. `emitPermutationUnit(Lane&, const PermutationPlan&, Lane::Value level,
Lane::Value unit)` owns the "level 0 is a chunk, any other level is a merge" dispatch, so a
lane whose level is a runtime value and a lane whose level is a concrete constant drive the
same function. The phase-0 iota and the final dimension-zero gather of native CPU and CUDA
(`randomShuffle.cpp`, and `randomShuffle.cu` through `ops::helpers::gather()`) are
hand-written outside the shared templates: both parallelize per element (a thread pool or a
CUDA grid-stride loop), a granularity different from `emitPermutationChunk` and
`emitPermutationMerge`, whose `loop()` is sequential within one unit, and a shared
`Lane::loop()` would serialize the range on one thread (CUDA) or repeat it on every worker
thread (CPU's `Threads::parallel_for`). The compiled lanes' iota and gather are
`emitPermutationIota` and `permutationGatherSource`. A permutation advances the generator by
`PermutationPlan::steps()`, not by the element count every other random row advances by.
Amended 2026-10-29:
`NativeSlotRegion::execute()` (ADR-0141 native-slot-region admission, used by the OneDNN,
OpenVINO, ACL and MLX graph backends to splice a slot's own native op into a compiled
island when the lane's ExprOp/TensorOp table has no primitive for it) runs the admitted op
in a scratch `Context`. A stateful op reads its generator from that `Context`; a `Context`
nobody bound resolves to a fresh, default-seeded generator disconnected from the caller's
seeded `Nd4j.getRandom()` and from the plan's own generator state, so the backend would run
the literal native kernel and still draw different numbers. `OP_TRAIT_STATEFUL` is the one
central signal for "this call draws from the context generator", resolved per call for the
argument-gated ops (`NativeSlot::resolveArgumentGatedRandomState`) before a slot reaches
backend admission; it covers every KernelSpec-derived random op (`random_poisson`,
`random_gamma`, `multinomial`, `normal`, `uniform`, `exponential`, `bernoulli`,
`dropout`, ...) and the legacy `LEGACY_RANDOM` family.
`nativeSlotRegionRejection(slot, callerBindsRandomGenerator)` declines an
`OP_TRAIT_STATEFUL` slot unless the caller states that its own execute() path binds the
generator, and the region binds it as follows.

`NativeSlotRegion::execute()` binds the SAME generator the plan's slot-by-slot executor
binds to every slot's own `Context` -- `Context::bindRandomGenerator`
(`ContextPrototype.h`), the identical call `NativeDynamicShapePlan::bindRandomGenerator`
makes for `contextPool_[i]` on every plan `execute()` -- at its own call time, never at
island-compile time. `execute()` takes an optional `RandomGenerator* generator`; when
non-null it binds it to the scratch `Context` before the op runs, and on a thrown exception
or non-OK status (the op may have drawn some values before failing) restores the
generator's pre-call snapshot before propagating the failure -- a trivial 16-byte value
copy (`RandomGenerator.h`) that gives a caller-driven retry of one logical execution
(e.g. an output-size-mismatch retry) the identical redraw instead of compounding draws,
the same shadow-copy/advance/commit-on-success pattern `MlirCpuGraphBackend.cpp` uses for
the compiled lane. `nativeSlotRegionRejection`'s `callerBindsRandomGenerator` parameter
(default `false`, which declines every `OP_TRAIT_STATEFUL` slot) is the caller's assertion
that its own execute() path resolves `slot.runtimeRandomGenerator` fresh at its OWN
actual-execution point and threads it through. `runtimeRandomGenerator` is the plan's
stable `&planRandomState_`, refreshed on every `bindRandomGenerator()` call for every
`OP_TRAIT_STATEFUL` slot (`NativeDynamicShapePlan.h`'s `bindRandomGenerator` loop), so a
backend needs no plan-side support: it resolves the slot's generator when it executes, not
when it compiles. OneDNN reads `supplySlot.runtimeRandomGenerator` directly inside
`executeSegment()`, a live reference at actual-execution time. MLX and ACL keep a stable
`const NativeSlot*` (an address into the plan's own `slots_` array, fixed for the plan's
lifetime, like `contextPool_`) captured at island-build time, and dereference
`->runtimeRandomGenerator` fresh inside MLX's deferred `encoder.dispatch()` callback and
ACL's `IFunction::run()` respectively -- both of which run at MLX's or ACL's own, later
scheduling point, so a generator pointer VALUE captured there (rather than the stable slot
address) would be stale, and a reseed between calls would never reach it.
`CpuIslandSupplier.h`'s `executeCpuIslandSupplier` (shared by MLX and OpenVINO) threads the
optional generator through unchanged for callers that do not pass one.

OpenVINO's `NativeSlotRegionOp` is a disk-cacheable `ov::Node` (its spec round-trips
through IR attributes so a cached compiled model can rebuild it with no compile-time
context at all) dispatched from an unknown CPU-plugin worker thread at `evaluate()` time.
The node that evaluates is never the node the backend built: `compile_model` clones the
model, a cache_dir import deserializes it, and a topology-shared `CompiledModel` is built
from another model. A generator pointer set on the build-time nodes cannot reach the nodes
that evaluate, so the generator state travels as data: a stateful `NativeSlotRegionOp`
(`OP_TRAIT_STATEFUL`, serialized as its `generator_state` attribute) takes the
`RandomGenerator`'s 16 bytes as a trailing `4 x i32` input and returns the advanced bytes
as a trailing output (i32 is the CPU plugin's native integer; its precision pass converts
an i64 edge to i32 values). `emitOpenVinoNativeRegion` threads one generator-state edge
through the island's stateful regions in slot order, so each draws after the previous one,
and the island exposes it as its last Parameter and last Result
(`OvIsland::generatorStateParameter`/`generatorStateResult`). Every
`OpenVinoGraphBackend::executeSegment()` call stages
`slots[nativeSlot].runtimeRandomGenerator` through its `kernelspec::RuntimeStateStaging`
into that Parameter, and commits the Result's state only after the island ran;
`evaluate()` threads a local generator built from the input into
`executeCpuIslandSupplier`. Both OpenVINO `nativeSlotRegionRejection` call sites
(`OpenVinoGraphBackend.cpp`, `OpenVinoKernelExprLane.cpp`) pass
`callerBindsRandomGenerator = true`, and the lane table registers
`bindingNativeRegionRandomGenerator()` like ACL, MLX and oneDNN Graph.
`DelegationLaneRuntimeContractTest` asserts the OpenVINO lane draws exactly once per
logical execution and matches the native sequence for the same seed.

Amended 2026-11-15: the central (KernelSpec) lanes implement PERMUTATION (`random_shuffle`)
from the shared permutation templates: the streamed lanes run it as the stages of one
plan over a computed-address index scratch; the whole-space lanes that declare a
tensorized carried region carry the permutation as loop-carried tensors, in slices that
each fit the trace extent the lane's provider declares (an unbounded extent is one slice
per loop), so no row count is capped or declined; and every other lane declines it
through the carried-region decline (see Shuffle permutation program on the generated
lanes).

## Context

`Nd4j.getRandom().setSeed(...)` is how ND4J callers make random draws reproducible,
and `Nd4j.exec(CustomOp)` honors it: `DefaultOpExecutioner.initOpContext` copies the
thread generator's state into the op's context and the executioner copies the advanced
state back. SameDiff did neither:

- The standard session runs every op through an `OpContext` of its own. A native
  context's generator is seeded from the clock (`RandomGenerator(0, 0)`), so random
  ops ignored `setSeed`, and two runs of a graph never drew the same values.
- A DSP plan executes its slots with step contexts that are seeded the same way.
  Once a plan captured a CUDA graph, its replays repeated the draws of the capture.
- Unseeded dropout (seed argument 0) built `RandomGenerator(3019, 0)` on every
  execution: the same mask forever, so dropout did not drop anything new.
- `getOpTraits` returned 32 bits and cut off `OP_TRAIT_STATEFUL` (bit 32), so Java
  could not tell a random op from a deterministic one. Constant folding guessed from
  the Java class's package and folded `random_crop`, whose class lives elsewhere.

The kernels themselves had defects that a seeded generator exposes: gamma samplers
shared a function-level static draw index (a data race across OpenMP threads), CUDA
gamma started every element of a row at the same uniform, CUDA Poisson read its
`DOUBLE` temporaries as the output type, Poisson drew one uniform per row and looped
forever once `exp(-lambda)` underflowed, integer uniform and Poisson never advanced
the generator, and `set_seed` seeded a copy of it.

## Decision

### One generator per thread

A random op draws from the thread's `Nd4j.getRandom()` generator itself. Whoever
executes the op binds that generator to the op's context for the execution, and the op
advances it in place. No state is copied in or out, so an execution never reads the
generator on the host:

- `Nd4j.exec(CustomOp)` binds the context it creates
  (`DefaultOpExecutioner.bindRandomGenerator` / `releaseRandomGenerator`, through the
  native `bindGraphContextRandomGenerator`). The standard session binds its own context
  the same way for every op whose descriptor declares `OP_TRAIT_STATEFUL`
  (`InferenceSession.execWithThreadRandom`; `TrainingSession` shares it). A generator
  with no native state is copied through the context and back.
- A DSP plan execution binds the framework generator to the plan
  (`DynamicShapePlanExecutor` → `setPlanRandomGenerator` →
  `NativeDynamicShapePlan::bindRandomGenerator`). Every slot context binds the plan-owned
  generator `planRandomState_`, whose address is stable for the plan's lifetime.
  `bindRandomGenerator` moves the framework generator's stream into it, and
  `publishRandomGenerator` moves it back at the outermost `execute()` exit. A plan with
  random slots executed without a binding fails at its first random slot
  (`requireBoundRandomGenerator`) instead of drawing from a stale generator.
  `autoregressive_decode` binds its nested plans to its own context's generator
  (`block.randomGenerator()`).

An op is random for its arguments: `OP_TRAIT_STATEFUL`, narrowed by the descriptor's
argument gate (`OpDescriptor::setRandomStateArgumentGate`, `consumesRandomState`).
`dot_product_attention_v2` draws its dropout mask only in training with a dropout rate
above 0, so only those calls bind and advance the generator. Plan slots resolve the
gate once their arguments are set (`NativeSlot::resolveArgumentGatedRandomState`).
Its slots used to keep a generator seeded from the clock, so `Nd4j.getRandom().setSeed`
did not reproduce attention dropout, and a gradient check of it compared different masks.

### Random slots under capture

Random slots stay inside CUDA graph capture. The plan generator owns a device-resident
(root, node) state on every device its random segments target
(`graph/RandomGeneratorDeviceState.h`, `legacy/cuda/NativeOpExecutioner_random.cu`). The
kernels read that state in place, and a captured one-thread kernel advances it by exactly
the `rewindH` steps the host applies eagerly, so every replay draws fresh samples with no
host wait. Moving the stream between the framework generator and the plan generator is a
device-to-device copy when the newest value lives on the device. A host reseed reaches
the next replay through a stream-ordered device write, and a host read copies the state
back only on demand.

`isCapturable()` keeps host-live slots out through `OP_TRAIT_NATIVE_HOST_LOOP`
(`requiresLiveHostExecution()`): `get_seed`, `set_seed` and `random_crop` declare that
trait on their own descriptors. A capture records device work only, so their host step
would be frozen at capture time. All shuffle permutations, vectors and rows alike, draw
on the device. There is no name/shape-specific capture exception.

The Vulkan recorder uploads a random op's state as a replay input
(`VULKAN_EMITTER_TRAIT_RANDOM_STATE`) from the slot context's generator, which resolves to
the plan generator. CPU functional replay re-executes every op live.

### A rejected call leaves the generator unchanged

A random op validates its arguments and output before its seed argument or its draw
touches the generator, and advances the generator only once the draw is launched (CUDA)
or written (CPU). A call that throws therefore leaves the generator as it was, and a
reseed after a failure reproduces a fresh run. On CUDA the lease from
`randomStateAcquire` is released only by `randomStateAdvance`: an uncaptured generator
without a device copy gets a scratch device copy from the pool, which the advance frees.
Nothing that can throw sits between the acquire and the advance: the special-buffer
preparation and launch dimensions come before the acquire, and the error check after
the advance. Where a launch selector can throw (the legacy `execRandom` overloads), the
throw releases the lease with zero repeats (`randomStateAdvance(..., 0, 0)`), which frees
a scratch copy without advancing, and rethrows.

The same "advances only once a draw is written" rule applies to a call that succeeds but
whose output has zero elements, not only to one that throws: a zero-extent output draws
nothing, so the generator must stay exactly as it was, the same rule the dropout family
already states explicitly (see Seeds below, "An empty input draws nothing and leaves the
generator unchanged"). `rewindH` is not a no-op for `steps == 0` -- it unconditionally
permutes `_nodeState` -- so skipping it requires guarding the *call*, not just its
argument, with the same `output->lengthOf() > 0` check the launch itself needs; the
`fillRandomGamma_`/`fillRandomPoisson_`/`fillRandomUniform_`/`fillRandomMultiNomial_`
pairs in `helpers/{cpu,cuda}/random.cu(.cpp)` follow this for every distribution they
implement. The legacy `execRandom` overloads (`legacy/{cpu,cuda}/NativeOpExecutioner_random`)
return before any launch, lease or advance for a zero-extent output. The compiled lanes
match: Triton releases the lease without advancing, and the Vulkan recorder records an
empty random output as the same deliberate no-op as any other empty output.

### Seeds

Every random op reads its seed argument the same way
(`helpers::applySeedArgument`): a nonzero seed fixes the generator's states, so the
op's draws depend on the seed alone; 0 or no seed uses the context's generator.
Dropout keeps its fixed mask for a nonzero seed and draws a new mask from the
context's generator for seed 0. The whole dropout family follows that rule through one
contract (`helpers/dropout.h`): `dropout`, `alpha_dropout`, attention dropout and
`fused_bias_dropout_residual` (only in training with p > 0) draw the stream
`RandomGenerator(DROPOUT_ROOT_SEED, node)`, where the node is the seed, or for seed 0 the
context generator's node state, after which the generator advances by the element
count. An empty input draws nothing and leaves the generator unchanged. On CUDA the node
state is read on the device and advanced on the stream, so a captured graph draws a new
mask on every replay. The NVRTC, PTX and Triton compiled lanes read and advance the same
lease through the one GPU binding of a central runtime-state operand
(`gpu/GpuRuntimeStateBinding.h`, over the `RandomGeneratorDeviceState.h` API): a nonzero
seed is applied via `kernelspec::applyRandomSeedArgument` before every launch (never only
the first execution of a compiled plan), a stream the dispatch derives from a local root
is a binding-owned `RandomGenerator(root, node)` that is never persisted, and the
plan-bound generator advances by `kernelspec::runtimeStateAdvanceSteps` after the launches
that read it. `set_seed` seeds the context's active generator (the
bound framework generator when one is bound) with the same rule, replacing both states
as `Nd4j.getRandom().setSeed` does, and marks the host value written
(`randomStateHostWritten`), so the ops that follow draw from the seed alone whatever
the generator held before. Seed 0 leaves the generator, and its device copy, as they are.

The token samplers follow the same rule, with a positive seed as the fixed case.
`gpu_top_k_sample` and `gpu_top_p_sample` draw one value per row from the context's
generator and advance it by the row count. `token_sample` and `xtc_filter` keep the
draw layout every backend shares (`tokenSampleUniform` of a root seed), so a seed of 0
or below takes one root from the generator (`tokenSampleContextRoot`) and advances it
by one step; it no longer reads the clock. All four declare `OP_TRAIT_STATEFUL`;
`xtc_filter` consumes the generator only when its probability (T-argument 0) is
positive, and greedy selection reads none. On CUDA the kernels read the root from the
device-resident state, so each replay of a captured sampler draws fresh values, and a
generator seeded through `Nd4j.getRandom().setSeed` reproduces them. Host decode
sessions (`autoregressive_decode`, `SdxGenerationSession`) keep their per-session root.

### Traits reach Java whole

`getOpTraitMask` returns all 64 bits (`getOpTraits` stays for its callers and returns
the low 32). Java reads traits through `OpTraits`, one memoized lookup shared by the
DSP compiler, the session and the optimizers. Constant folding skips `RandomOp` and
every custom op that declares `OP_TRAIT_STATEFUL`; `dropout`, `alpha_dropout`,
`fused_bias_dropout_residual` and `random_crop` now declare it. `fused_bias_dropout_residual`
gates the trait on its arguments (`setRandomStateArgumentGate(0, 0)`), so inference calls
stay capturable and foldable.

### Samplers

Gamma (Marsaglia and Tsang, with the shape-below-one boost) and Poisson (Knuth below
lambda 10, Hormann's PTRS from 10 on) live once in `helpers/random.h` as host/device
functions used by the CPU and CUDA helpers. Element `e` of a fill draws its own
counter range of the generator (`e * 2^16 + j`), so the result does not depend on how
threads or blocks split the work, and a fill advances the generator once
(`rewindH`). The draws of one element are independent because the generator's
values at neighbouring indices are (see The generator). Parameters are broadcast
and converted to the compute type (float, or double for a double output) once per
fill (`randomParameter`). The output type is the D-argument when one is given, else
the type of the shape parameter (alpha, lambda); `RandomGamma` and `RandomPoisson`
report the same type to SameDiff. The TensorFlow importers carry Poisson's `dtype`
attribute as the D-argument; TensorFlow's Gamma output already has alpha's type.

An integer `randomuniform` fill advances the generator by its element count, as a
floating fill does, on CPU and CUDA alike.

### The generator

`RandomGenerator`'s value at an index was a hash of the index and the low 32 bits of
each state. Neighbouring indices hashed into correlated values (a lag-1 correlation
of -0.0475 in the samplers' draw layout), which biased Gamma(0.5) and Poisson(0.5),
and states that differed only in their high bits drew the same stream. The value at
an index is now a Philox4x32-10 block (Salmon et al., SC'11; the generator of cuRAND
and Random123): the key is the root state and the counter is (index, node state), so
every bit of the index and of both states reaches every output bit.

- A float is the top 23 bits of word 0 (`relativeT<float>`), a double the top 52 bits
  of words 1 and 0 (`relativeT<double>`; it used to widen a float unless built with
  `__DOUBLE_RNG__`). Integer and half-precision values derive from these as before.
- The Vulkan lowering of the `RANDOM` recipes computes the same block with 32 x 32 ->
  64-bit multiplies (`arith.mului_extended`), so it needs no Int64 capability; its
  state words carry both halves of each state.
- A seed s sets the states (s, s ^ 0xdeadbeef) everywhere: `applySeedArgument` and the
  backends' `NativeRandom.setSeed`. CPU and CUDA sign-extended the constant to 64 bits
  and Vulkan did not, which the old hash could not see.

### Draw layouts

A legacy random op's element is a function of the draws at fixed indices, so every
backend that implements it computes the same draws: CPU and CUDA from
`random_ops.h` and `special_random_ops.h`, Vulkan from the `RANDOM_GENERIC`
lowering. For an output of n elements, element e:

- The elementwise ops (uniform, dropout, Bernoulli, merge, choice, exponential) draw
  index e.
- The Gaussian and log-normal draw the pair (e, e + m) for e < m = ceil(n / 2) and
  take its cosine sample; element e + m takes the same pair's sine sample.
- Binomial trial t (0-based) draws index e * trials + t.
- The truncated normal's first draw is exactly the Gaussian's own sample for element e
  (the cosine sample of pair (e, e + m) for e < m, the sine sample of pair (e - m, e)
  otherwise). Each rejection (attempt k, 1 <= k <= 32) then draws a fresh pair the first
  draw and every other attempt never touch, 2 k s + e and 2 k s + e + s where
  s = 2 m, and always takes its cosine sample. The first draw, or failing that the first
  rejection attempt, within two standard deviations is the element's; exhausting all 32
  rejections sets the element to the mean exactly, not a further clamp. Elements depend
  on no other element's draws.

`LegacyRandomOpsReferenceTest` reproduces these layouts in Java from
`PhiloxReference` and holds every backend to them.

### Draw types

Two functions in `kernelspec/RandomGenerationContract.h` name the types of a legacy
random draw, and the native op, the central row program and every lane read them:

- `randomFamilyDrawStorage(storage)` is the type the drawn values are held in until
  the store. HALF, BFLOAT16, FLOAT and DOUBLE are drawn in themselves; every other
  storage (BOOL, the integers, FP8) is drawn in the compute type and converted to the
  storage once, on store.
- `randomFamilyComputeType(storage)` is the floating type the arithmetic runs in:
  FLOAT for HALF, BFLOAT16, FLOAT, FP8, BOOL and the integers up to 32 bits, DOUBLE for
  DOUBLE and the 8-byte integers.

Every rounded step of a random body (a `storageRound`, a scalar argument such as
lambda) rounds into the draw storage, not the compute type. The exponential ops showed
the difference: a HALF or BFLOAT16 output rounds lambda and the logarithm's quotient to
16 bits, as the native loop instantiated in that type does.

The storage these functions are asked about is the output's, except where the op
draws in another operand's type. `RandomGenerationOperands::drawnInput` names that
operand, and `Choice` is the one op that sets it: `Choice<X, P>` draws
`relativeT<P>` and walks the cumulative distribution in the probabilities' type, so
its draw storage is `randomFamilyDrawStorage(probabilities)` and the chosen source
element is copied in its own type. The native op follows the same rule for
probabilities that are not floating: it converts them once to the walk type before the
walk (`LegacyRandomOp`, `helpers::assign`) instead of rejecting them, so integer and
BOOL probabilities are accepted on every backend that runs the op. A probabilities
array whose type differs from the source's takes the same path.

### Shuffle permutation program (W4)

`kernelspec/PermutationTemplates.h` owns Fisher-Yates, merge transitions, draw
addressing, and the plan's own offset/unit math once
(`permutationOffset`/`Units`/`UnitOffset`/`UnitLength`/`UnitFirst`/`UnitDraw`), as
`Lane`-templated functions. Native CPU/CUDA walk them with `NativePermutationLane`
(`randomShuffle.cpp`, `randomShuffle.cu`), lifting an already-concrete level and unit with
`lane.constant`; every compiled lane walks them through the central program of the next
section (`PermutationWalkLane`, `PermutationTensorLane`), where the level is the stage's
plan constant and the unit is the stage's position. For length n = input dimension zero:

- Choose the smallest power p with `(n >> p) <= 2^22`; use `2^p` chunks.
- Chunk c covers `[floor(n*c/2^p), floor(n*(c+1)/2^p))` and draws decreasing
  Fisher-Yates swaps from the chunk's offset, one draw per swap.
- Pass l has `2^(p-l)` independent units. Unit u of merge level l >= 1 joins chunks
  `[u*2^l, u*2^l + 2^(l-1))` and `[u*2^l + 2^(l-1), (u+1)*2^l)`, starting at offset
  o = `floor(n*u*2^l/2^p)` with range length m. It consumes exactly m+1 draws
  (the merge coins including the terminating one, then the trailing Fisher-Yates
  insertions) starting at `(n+2^p)*l + o + u`. The `+u` gives each unit its own
  terminating-coin word, so every unit of every level has a disjoint draw span;
  `PermutationPlan::unitDraw` is the only place that formula exists.
- Advance exactly once with `rewindH(n-1)` when p=0, otherwise
  `rewindH((n+2^p)*(p+1))`. Empty tensors, scalars and n<=1 do not call rewindH.
- Every rank shuffles an iota index vector of length n, then gathers dimension-zero
  slices. Thus a row permutation equals a shuffled vector of row indices even for
  n>2^22, and CPU and CUDA take the one threshold from `PermutationPlan`, not from block
  dimensions or a row path of their own.
- Aliasing uses an immutable device/host snapshot before gather; in-place and
  out-of-place calls consume identical draws and return identical permutations.
  Gather handles each operand's own offset, order and strides without ews().
- Native CUDA leases generator state for all permutation passes and the gather,
  advances on-stream, and releases a failed lease with zero repeats. A compiled lane
  draws the same words through the central program of the next section: each stage
  rebuilds `PermutationPlan` from the row count and walks `emitPermutationSlice`, so no
  range, offset or draw coordinate is stored in a lane's program, and the dispatch's
  draw count is `PermutationPlan::steps()`.

`RandomFamilyRawBitParityTest` holds each compiled lane's `random_shuffle` to the native
permutation bit for bit, including a size past the single-chunk bound
(`PERMUTATION_LARGE_ROWS`: power 2, so merge levels run), and
`VulkanRandomShuffleChoiceParityTest` runs the same cases on Vulkan with in-place,
state-advance and fewer-than-two-row calls. Syntax-only checks are not runtime or
performance evidence; these programs require linked cross-backend validation.

No compiled lane keeps a driver of these templates of its own: native CPU/CUDA keep
`NativePermutationLane`, and every compiled lane runs the one central program of the next
section.

### Shuffle permutation program on the generated lanes

`random_shuffle` is a program of the random-generation family like every other draw:
`RandomFamilyProgram::PERMUTATION`, planned by `randomFamilyPlanOf` from the dispatch
alone. The output has the input's shape and storage. Every storage the native op accepts
is admitted: the rows move as exact copies (HALF and BFLOAT16 are held as FLOAT32, every
other storage as itself), never narrowed through a computation. A rank-0, empty or
single-row input is a copy that draws nothing, and the generator advance stays
`PermutationPlan::steps()`. A permutation has fewer than `PermutationPlan::kRowLimit`
(2^40) rows, because `permutationOffset`'s two-word product stays inside signed INT64
below that bound. The bound is one constant on every backend. `PermutationPlan`'s
constructor THROWs above it, naming the limit, so the native CPU and CUDA helpers error
instead of computing wrapped offsets, and the planner declines the compiled lanes at the
same size. `ProgramPlanSelfCheckTest` checks both sides of the bound.

The unit programs stay single-source in `PermutationTemplates.h`. `loop(count, bound,
body)` and `whileLoop(state, bound, condition, body)` take a plan-time `bound` beside the
runtime count. `NativePermutationLane` ignores it, so `randomShuffle.cpp`/`.cu` and the
native bits are unchanged. A compiled lane emits `bound` rounds and runs the first
`count` of them, and the merge round masks itself by the state's `active`, so a lane that
runs a fixed number of rounds and one that loops until the condition fails reach the same
state and the same swaps. A predicate is a 0/1 INT64, so a loop carries it. The draw is
`RandomGenerator::relativeLong` as the shared `relativeRandomDrawProgram(INT64)`: the
Philox word pair joined by `relativeLongFromWords`, over INT64 counters.

Streamed lanes run one dispatch as the stages `randomPermutationStages` plans, over three
plan scratches: the INT64 row permutation, the input's snapshot in the output's storage,
and the merge units' states (`PermutationMergeField`, INT64 per unit; only past one
chunk). The stages are an iota over the rows; the level passes (positions = the level's
units; `KernelStage::part` selects the stage); a snapshot of the input; and the gather of
the snapshot's rows in the permuted order. The scratch is addressed at calculated slots
through `LaneComputedScratch<Lane>` (the exact index/value bridge, condition
`LANE_INDEX_BRIDGE`, which `TOKEN_FILTER`, `CarriedRegion` and `KV_SCATTER_DYNAMIC` spell
the same way), a swap is a `WHEN` under `PredicateScope::PER_LANE`, and a loop is the
bounded `LOOP`. The snapshot is unconditional: a slot descriptor carries no input/output
alias information, and a snapshot of an input that is not the output changes no value,
so in-place and out-of-place calls return the same permutation as native's conditional
snapshot. No stage runs more than `PermutationPlan::kSliceRounds` (2^19) rounds of a
loop: a loop of up to `n` sequential rounds is a run of stages and the merge state
round-trips through the state scratch, so no single dispatch outlives a device's
submission watchdog and `n` is not capped (at 8,388,610 rows, power 2, the plan is 59
stages).

Every value of a stage is declared in the space the stage presents
(`randomPermutationStageSpace`): the rows for the iota, the units of a level for the level
passes, and the output's shape for the snapshot and the gather. ADR 0162's presentation
rule holds those values one per position, and the plan-level self-check's
`PERMUTATION_STAGE_SPACES` lines verify it with no lane.

Whole-space lanes hold no scratch they could write at a calculated address. A lane that
declares a `TensorizedCarriedRegionProvider` (StableHLO, MLX, OpenVINO) carries the
permutation as one `[rows]` INT64 tensor through the program's loops
(`TensorizedPermutationRegion`, one stage): every unit of a level runs together as the
tensors of one `[units]` domain, a swap is two gathers and two `scatterUnique`s (the
slot ranges of two units are disjoint, so the destinations are unique and in range, and
a unit that does not run names its own first slot for both ends, which rewrites what it
read), the loops are the lane's `LOOP` token, and the output is the input's rows
gathered by the final permutation. The input is an immutable value there, so no snapshot
is needed.

The provider declares the trace extent it can carry as `kTraceRounds`, the most loop
rounds one trace holds (`TensorizedTraceRounds<Lane>`, `TensorizedCarriedRegion.h`). A
provider that declares none is unbounded, because its loop is a device loop whose trace
does not grow with the rounds it runs: StableHLO (`stablehlo.while`) declares
`kTensorizedUnboundedRounds`, and OpenVINO's loop (`ov::op::v5::Loop`) is the same kind.
MLX unrolls a loop into a lazy graph, one copy of the body per round, so its provider
declares `kTensorizedUnrolledRounds` (256). The program cuts each level's loops into the
slices `randomPermutationSlices(rows, extent)` plans, each of at most `extent` rounds (an
unbounded extent is one slice per loop), and carries the permutation and the merge states
across each cut as the stage's own loop-carried values. A lane of a finite extent supplies
`tensorizedRealize`, which ends the trace at a cut: MLX evaluates the carried arrays
(`mx::eval`), so its lazy graph holds one slice at a time whatever `rows` is. The extent
shapes the program; it never caps `rows` and never declines a permutation. The slices are
the `emitPermutationSlice` steps the streamed lanes run as stages, so a sliced run and the
one-stage `emitPermutationUnit` run return the same permutation bit for bit.
`ProgramPlanSelfCheckTest` asserts that through `kernelSpecProgramPlanSelfCheckReport`,
for MLX's extent and a row count above it, and asserts that every slice fits the extent.

ACL, NNAPI and oneDNN Graph declare no such provider: ACL and
NNAPI expose only the gather half of the provider contract
(`AclKernelExprLane.cpp:713-728`, `NnapiKernelExprLane.cpp:514-577`: no
`tensorizedScatterUnique`, `tensorizedLoop`, `tensorizedCoordinate` or provider type) and
oneDNN Graph none of it (`OneDnnGraphKernelExprLane.cpp` has no `tensorized*` member; its
table supplies TAKE and WHEN). They decline a permutation of two or more rows with the
carried-region reason, like every other carried program they cannot host; fewer than two
rows is the copy above, which needs no carried region.

The registry states it as `ProgramCondition::RANDOM_PERMUTES` (a program of two or more
rows): `{FILL, TAKE, SELECT, LOOP, WHEN, NARROW, WIDEN}` on a streamed lane that holds
`LANE_INDEX_BRIDGE`, `{FILL, TAKE, SELECT, LOOP, NARROW, WIDEN}` on a whole-space lane,
which declines unless `LANE_TENSORIZED_CARRIED_REGION` lifts it.

## Consequences

- `Nd4j.getRandom().setSeed(s)` reproduces a SameDiff graph's random outputs on both
  paths, and every execution draws new values.
- A plan with random ops keeps them inside its captured graphs, so random ops do not
  split captured islands. Each plan execution makes one JNI call to bind the generator
  (O(1) when the binding is unchanged) and never waits on the host for it.
- Results of the gamma and Poisson ops differ from before for the same state: the
  algorithms and the draw layout changed.
- Every seeded random output differs from before (uniform, normal and Bernoulli fills,
  dropout masks, shuffles and the samplers), on every backend alike. Tests compare
  draws with `PhiloxReference` instead of recorded values.
- `getOpTraitMask` is declared once in `legacy/NativeOps.h` and mirrored by the `NativeOps`
  interface, and every backend's generated bindings (`Nd4jCpu`, `Nd4jCuda`, ...) are
  generated from that header, so `OpTraits` reads the whole 64-bit mask on any backend.

## References

- `libnd4j/include/graph/RandomGenerator.h` (`philoxBlock`),
  `graph/vulkan/VulkanOpLowerings.cpp` (`RANDOM` recipes)
- `libnd4j/include/graph/RandomGeneratorDeviceState.h`, `NativeDynamicShapePlan.h`
  (`bindRandomGenerator`, `publishRandomGenerator`, `requiresLiveHostExecution`,
  `resolveArgumentGatedRandomState`, `isCapturable`), `OpDescriptor.h`
  (`setRandomStateArgumentGate`, `consumesRandomState`)
- `libnd4j/include/ops/declarable/helpers/random.h`, `helpers/impl/random.cpp`,
  `helpers/impl/random_crop.cpp`
- `libnd4j/include/graph/kernelspec/PermutationTemplates.h`, `RandomStageHooks.h`
  (`PermutationWalkLane`, `PermutationTensorLane`, `randomPermutationStages`,
  `randomPermutationSlices`), `TensorizedCarriedRegion.h` (`TensorizedTraceRounds`,
  `tensorizedRealize`), `TensorizedPermutationRegion.h`, `LaneComputedScratch.h`
- `InferenceSession.execWithThreadRandom`, `DefaultOpExecutioner`
  (`bindRandomGenerator`, `releaseRandomGenerator`), `DynamicShapePlanExecutor`
  (`setPlanRandomGenerator`), `OpTraits`, `ConstantFunctionOptimizations`
- `platform-tests`: `SameDiffRandomStateTest`, `RandomGeneratorPhiloxTest` (with
  `PhiloxReference`, checked against Random123's known answers),
  `DspRandomOpReplayTest`, `DspAttentionDropoutReplayTest`,
  `AttentionDropoutRandomStateTest`, `RandomOpFailureAtomicityTest`,
  `TokenSamplerRandomStateTest`, `DspGammaPoissonReplayTest`,
  `RandomFamilyRawBitParityTest`, `VulkanRandomShuffleChoiceParityTest`,
  `ProgramPlanSelfCheckTest`
