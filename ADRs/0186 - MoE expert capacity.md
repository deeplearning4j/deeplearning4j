# ADR 0186: MoE expert capacity

## Status

Accepted (2026-11-19). It applies to `mixture_of_experts` and `moe_shared_experts`, on CPU and CUDA.

## Context

Both mixture-of-experts ops take a capacity factor as tArg 0, and they disagreed about it:

- `moe_shared_experts` applies it. Its generic op reads tArg 0, the CPU helper decides the capacity across all tokens
  after routing every token, and the CUDA path adds a routing kernel and a capacity kernel in front of the expert kernel
  when a limit binds.
- `mixture_of_experts` accepted it and ignored it. The Java `MixtureOfExperts` op defaulted to `1.0` and always sent it;
  the generic op never read it (`generic/nn/attention/mixture_of_experts.cpp`: "accepted from the Java op and not used");
  `headers/nn.h`, the Java class documentation and `NeuralNetwork.kt` all said "applies no per-expert capacity limit". The
  list overload `mixtureOfExperts(..., int expertCapacity, ...)` of the helpers also accepted a capacity ("maximum tokens
  per expert") and dropped it.

A caller could therefore set a capacity on one op and see it do nothing on the other, with a default (`1.0`) that means
"each expert takes its fair share" on the op that applies it.

## Decision

### The rule, for both ops

- **Capacity.** `capacity = ceil(capacityFactor * tokens * topK / numExperts)` assignments per expert, where
  `tokens = batch * seq_len` and an assignment is one (token, expert) pair. The product is formed in double from the
  factor and the integer extents, so it is the same on every backend. A token selects an expert at most once, so no
  expert is ever given more than `tokens` assignments: a capacity of `tokens` or more never binds and is the same as
  unlimited. A positive factor yields at least one slot even where the product underflows below one.
- **Unlimited.** An absent argument, or a factor `<= 0`, is unlimited. `moe_shared_experts` already read it this way.
- **NaN is rejected.** It compares false against every bound and would silently read as unlimited. The generic ops
  `REQUIRE` it away, the shared helper function throws, and the Java classes reject it with an `IllegalArgumentException`.
- **Order.** The assignments are visited in ascending flat token order (`b * seq_len + s`; inside a token the order never
  matters) and an expert keeps the first `capacity` assignments it is given. Which assignments stay depends only on the
  router's selection and the token order, never on a thread schedule.
- **A dropped assignment contributes nothing** for that token and expert. Its score is not redistributed to the token's
  other experts and nothing is renormalized (`normalizeProbs` renormalizes the router's own top-k selection, before any
  drop). It adds neither the expert's result nor the expert's bias. The shared expert of `moe_shared_experts` is never
  limited, so a token that lost every routed expert is the shared expert's output alone; `mixture_of_experts` has no
  always-on expert, so such a token is the zero row.
- **The router's outputs are the router's.** `routerProbs`, `expertIndices` and (for `mixture_of_experts` with
  `returnRouterLogits`) `routerLogits` report the router's choice before any drop; an assignment the capacity dropped is
  still listed in `expertIndices`.

### One definition per backend family

- `ops/declarable/helpers/moe_expert_capacity.h`: `moeExpertCapacity(op, factor, tokens, topK, numExperts)` is the one
  formula (the capacity, `tokens` standing for unlimited, NaN rejected), and `moeAdmitAssignments` is the CPU admission
  scan. Both CPU helpers and both CUDA helpers use them; the two copies of the formula that `moe_shared_experts` carried
  in its CPU and CUDA files are gone.
- `ops/declarable/helpers/cuda/moe_expert_capacity.cuh`: the CUDA capacity kernel, moved out of `moe_shared_experts.cu`.
  One block per expert; thread `t` counts the assignments to the expert in its contiguous run of the token-ordered
  assignment list, thread 0 takes the exclusive scan of those counts, and each thread then walks its run in order and
  keeps an assignment while fewer than `capacity` earlier ones selected the expert. No atomics: the kept set is the same
  for every launch geometry and equals the CPU scan's.
- `mixtureOfExpertsSimple` takes the capacity in assignments (`sd::LongType expertCapacity`, `<= 0` or `>= tokens` is
  unlimited); the generic op converts the factor with `moeExpertCapacity`. The list overload `mixtureOfExperts` passes its
  `expertCapacity` straight through, so the argument it accepted is no longer dropped. `moe_shared_experts` keeps its
  helper signature (the factor), and the helper converts.

### Execution

- CPU, both ops: route every token (writing the router rows), run `moeAdmitAssignments` when a limit binds, then apply
  the kept assignments' experts. The per-token arithmetic is unchanged, so an unlimited call returns what it returned
  before.
- CUDA, both ops: without a limit the single expert kernel routes its own token, exactly as before. With a limit
  (`capacity < tokens`) the routing kernel routes every token and writes the router rows, the capacity kernel decides
  the kept set, and the expert kernel skips a dropped assignment (marked `-1`). The routing scratch is one INT32 expert,
  one accumulator-type score and one UINT8 keep flag per (token, rank), created only when a limit binds and released
  stream-ordered.

### Java and generated API

- `MixtureOfExperts.capacityFactor` defaults to `0.0`, like `MoeSharedExperts`, and the argument is sent only when it is
  positive. The generated convenience overloads that omit it (`SDNN.mixtureOfExperts`, `NDNN.mixtureOfExperts`, and the
  `moeSharedExperts` pair, whose generated default was still the stale `1.0`) now pass `0.0`, the default the op
  definition (`NeuralNetwork.kt`, the single source: both ops' `capacityFactor` args declare `defaultValue = 0.0` and
  their Doc blocks carry the capacity semantics) declares, so the default API stays unlimited. The generated
  `SDNN.java` / `NDNN.java` were re-verified against those `.kt` definitions text for text (defaults, signatures and
  Doc blocks agree); the generator run that reproduces them in one step is
  `cd codegen/op-codegen && ./generate.sh all`, followed by a diff of the two files, which must be empty.

### Speculative decoding (VLM)

The speculation policy reads its precondition where it is needed, not before it can be known: a decoder whose declared
logits output provably has a row per fed position (a prefill of more than one position) verifies drafts with that
output; a one-position prefill cannot tell that shape from a last-position decoder's `[batch, 1, vocab]`, so the
classification finishes at the first verify pass, where a last-position decoder is verified through the variable its
output was sliced from (resolved then, never up front). A decoder whose graph has neither decodes eagerly -- the
previously working behaviour, which an up-front failure had turned into a hard error -- and the first proposed draft
fails with the message naming this ADR, the output and `-Dnd4j.vlm.speculative=false`; the speculation that was asked
for is never quietly skipped. The verify logits are also held to the declared output's vocabulary extent: a
`strided_slice` that trims a padded vocab axis is named, never accepted silently.

### Compatibility

A graph serialized while the argument was accepted and ignored carries `1.0` as tArg 0 (the old Java default was always
sent). It now bounds every expert to its fair share, `ceil(tokens * topK / numExperts)` assignments; with balanced
routing nothing changes, with skewed routing the later tokens of an overfull expert lose it. This is a deliberate change
of behaviour: the argument now means what its name says. A caller that wants the old unlimited behaviour sends no
argument, a factor `<= 0`, or a factor `>= numExperts / topK` (whose capacity can never bind).

## Alternatives considered

- **Keep ignoring it on `mixture_of_experts`.** Rejected: the same argument means two things, and the Java default is the
  value that bounds the other op.
- **Remove the argument.** Rejected: serialized graphs carry it, and `moe_shared_experts` needs it.
- **Redistribute or renormalize the dropped score.** Rejected: it changes which experts a token's output depends on
  after routing and breaks the "router outputs are the router's" contract above. Dropping the assignment is the
  token-dropping formulation of expert capacity.
- **Atomic counters on the CUDA side.** Rejected: the kept set would depend on the arrival order of the blocks' threads;
  the scan makes it a function of the token order alone.

## Consequences

- The two ops agree on the argument, on CPU and CUDA, and an unlimited call is bit-for-bit what it was.
- A positive factor costs two extra small kernels on CUDA and one extra token-order pass on CPU; an unlimited call costs
  nothing extra.
- The ONNX importer (`MixtureOfExperts.kt`) builds the layer from composite ops and reads an `expert_capacity` attribute
  it does not use; it is not the native op and is not changed here.

## Tests

- `platform-tests/.../opvalidation/MixtureOfExpertsCapacityTest`: the drop rule on steered routing at several factors,
  a capacity equal to the load dropping nothing, random routing against a double reference with and without
  `normalizeProbs`, 150 tokens (the CUDA scan splitting the assignment list over threads), absent / `<= 0` / huge factors
  as unlimited, the old default `1.0` applying the capacity, NaN rejected by the native op and the Java class, the Java
  class sending the argument only when positive, the `Nd4j.nn` and `sd.nn` convenience overloads staying unlimited, and
  every floating type.
- `TestGraniteOps` (the `moe_shared_experts` capacity tests, unchanged) keeps exercising the shared definition from the
  other op.
- `TestMixtureOfExpertsOpValidation`: its raw-op helpers sent the old default `1.0`; they now send no capacity argument,
  which is what their unlimited reference computes.
