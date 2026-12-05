# ADR 0147: Native two-product materialization and lane arithmetic policy

## Status

Implemented in source. `sd_add_materialized` and the shared two-sided
`NativeFmaPolicy` decision preserve explicit arithmetic boundaries. Backend
builds and runtime qualification are still required; syntax checks do not
establish numerical parity, replay correctness, or performance. Extends
ADR-0141's primitive-scope contract.

## Context

For `a*b + c*d`, contracting the left product and contracting the right product
can produce different bits, including overflow, underflow, cancellation, and
signed-zero cases. A KernelExpr node use count is not the native compiler's DAG
use count after inlining, CSE, constant folding, and instruction scheduling.
`FmaContractionBodyTailDeterminismTest` documents native CUDA code regions
choosing opposite pairings for the same scalar expression. There was no unique
native bit result for a graph emitter to reproduce by guessing one operand.

The former shared helper rejected all two-product sums, including artifacts
whose own native arithmetic is separately rounded. Emission independently
short-circuited at the first product, so bypassing admission could select an
unproven left-product FMA.

## Decision

1. Define an actual native arithmetic primitive, `sd_add_materialized`, for
   source sites with ambiguous two-product contraction. CUDA uses `add.rn`.
   GCC 12+ host compilation uses its association barrier, preserving register
   allocation and vectorization without permitting producer contraction. Other
   host compilers use actual volatile operand materializations. Low-precision
   wrapper arithmetic retains its own result/promotion type. This is not a
   global compiler flag or a feature-disabling execution path.
2. Use that primitive at the ambiguous sum sites of SXELogitsSmoother,
   MishDerivative, PreciseGELUDerivative, and RationalTanhDerivative (also used
   by rationaltanh_bp). KernelSpec authors exactly those source boundaries with
   `materializedSum`/`ExprNode.noContraction`; a width-transparent storage cast
   does not erase them. No backend supplies another equation or FMA tie-break.
3. Require each participating lane to declare `NativeFmaPolicy`. CPU-MLIR's
   Strict primitives declare `SEPARATE`. CUDA lanes and Vulkan's native/shared
   explicit-GLFma lowering declare `CONTRACT_ONE_PRODUCT`; Triton's materialized
   matmul epilogue scope declares `SEPARATE`. An omitted declaration declines.
4. Admission and emission use one full, two-sided decision. Materialized sums
   emit their true rounded ADD, not a guessed FMA. Other single-product sums
   retain their existing explicit FMA optimization. An unannotated ambiguous
   sum in a contracting lane still needs native authority; emission throws if
   that requirement was bypassed rather than choosing a left/right tie.

## Compatibility and validation

This deliberately stabilizes the previously compiler-region-dependent native
rounding at the listed sites. It does not promise preservation of every result
produced by old native binaries whose body/tail regions disagreed. Native
artifacts and graph emitters must be rebuilt together.

The focused regression class `KernelTwoProductFmaPolicyTest` is supplied through
an idempotent deferred patch script while platform-tests is concurrently owned.
It inherits the native body/tail determinism matrix and reuses the catalog
raw-bit/lifecycle harness for all five rows at F32/F64. It requires EMIT (not
SUPPLY, DECLINE, or missing rows), real target execution, and the existing
four-call/native-oracle checks on Triton, NVRTC, PTX, Vulkan, or CPU-MLIR as
appropriate for the selected artifact. Runtime completion requires those tests
after the coordinator's serialized native/binding builds.

## Update (2026-10-25): igamma/igammac's continued fraction joins the site list

`igamma`'s KernelExpr validate fix (LOOP_CARRIED/LOOP_RESULT booleanness) made
`IGAMMA`/`IGAMMAC` admissible for the first time, which exposed a sixth
ambiguous two-product sum this ADR's decision list (item 2) did not yet name:
`templatemath.h`'s `igamma_detail::continuedFraction` (Legendre's continued
fraction for Q(a, x)) computes `pk = pkm1*z - pkm2*yc` and
`qk = qkm1*z - qkm2*yc` as plain subtraction, the same unresolved-by-source
"which product fuses into the subtract" ambiguity as `cross`'s native helpers.
Fixed identically to `cross` (see `KernelSpecOpTable.cpp`'s `cross` row and
`helpers/cross.h`/`helpers/cuda/cross.cu`): native now rounds each product
separately through `sd_add_materialized` before the negated-operand add, and
`KernelExprMath.cpp`'s `composeIgammaContinuedFraction` states the identical
boundary with `kernelspec::materializedSum` at the same two sums, so every
contracting lane (Triton, NVRTC, PTX, Vulkan) agrees with native instead of
rejecting the body outright (`FmaSumContraction`'s "two-product sum lacks an
explicit native arithmetic/materialization boundary").

This also exposed a separate, more general gap in the one meta emitter's own
admission walk (ADR-0141 Sec on `checkExprLane`/`emitExpr`): a `BOUNDED_LOOP`
node's body is a distinct `ExprGraph` (`KernelExpr.h`'s `loops_`), and
`detail::checkComposedExprLane` (`KernelExprEmitter.h`) only ever walked its
own graph's node list, never recursing into a loop body -- `emitExpr`'s
recursive `BOUNDED_LOOP` step called `table.emitNode` on every body node
directly, with no admission check at all (the loop body's upfront
`checkExprLane` call is unconditionally skipped whenever `loopCarriedBindings`
is non-null). So admission and build disagreed about a loop body's own nodes
by construction, not only for igamma's two unannotated sums -- any node-policy
rejection inside any future loop body would have the same silent admit-then-fail
mismatch this ADR's `FmaSumContraction` is otherwise careful to make a hard
contract. Fixed by making `checkComposedExprLane` recurse into every reachable
`BOUNDED_LOOP`'s body (same lane/table, same `composedBody()`/width resolution,
same `ExprGraphScope` save/restore the class already documented for exactly
this case) once its own `BOUNDED_LOOP` node legality passes; `checkExprLane`
recursing back into `checkComposedExprLane` means a nested `BOUNDED_LOOP`
inside a loop body is checked too. `ExprLaneTable::suppliedReach` had the
identical structural gap (a supplied op hidden inside a loop body was
invisible to the native-slot-region reach query) and was fixed the same way;
`planExprIdioms` needed no change, since each recursive call already computes
its own idiom plan scoped to the graph it is given.

Audited the rest of `igamma_detail` (`prefactor`, `series`, `lower`, `upper`)
and the `lgamma`/`digamma`/`polygamma`/`zeta` compositions mirroring native's
`sd_lgamma`, `diGammaScalarAcc`, and `zetaScalar` for the same unannotated
two-product-sum pattern: none of their ADD/SUB nodes resolve both operands to
a product (every other sum in those compositions pairs a product with a
non-product, or fails the walk on a SELECT/DIV/POW operand), so no further
`materializedSum` sites were needed there. `BOUNDED_LOOP` has exactly two call
sites in the whole codebase, both in `igamma`'s own series/continued-fraction
compositions, so the admission-recursion fix's practical effect today is
scoped to those two bodies; it is a general fix, not an igamma-specific one.

Builds, tests, and the DSP regression gate: **NOT RUN** by this change --
syntax-checked only. See the coordinator's `KernelSpecLaneRowParityTest` rerun
for the affected TRITON/NVRTC/PTX/VULKAN `igamma`/`igammac` EMIT cells.

## Update (2026-10-25): the eight optimizer-updater rows join the site list

`UpdaterScatterLaneParityTest` exposed the identical gap at
`kernelspec::OptimizerUpdaterContract.h`'s shared `emitOptimizerUpdater` (ADR
0141's optimizer-updater FUSED_LLM rows, `KernelSpecUpdaterScatterRows.h`):
eight of the ten updater kinds compute at least one state transition as a
plain `a*b + c*d` (nesterovs' `prev - lr*grad` and `prev + momentumT*state`,
rms_prop's `init*decay + grad^2*(1-decay)`, ada_delta's `msg`/`msdx`, the
`m`/`u` shared by adam/adabelief/ada_max/ams_grad, and nadam's `m`/`v`/inner
numerator -- three sites in nadam alone). Only `ada_grad_updater` and
`sgd_updater` have no two-product sum. NVRTC and PTX (both
`CONTRACT_ONE_PRODUCT`) threw `FmaSumContraction`'s "two-product sum lacks an
explicit native arithmetic/materialization boundary" the moment admission
cleared and the real build reached any of those sums; Triton's `nadam_updater`
additionally differed from native by 1 ULP (its default LLVM contraction
happened to pick a different pairing than native's actual compiled output for
that row's three-sum chain).

Fixed identically to `cross`/`igamma`: every listed native site in
`ops/declarable/helpers/{cpu,cuda}/updater*.{cpp,cu}` now rounds each product
through `sd::math::sd_add_materialized` before the add/subtract (a difference
is `sd_add_materialized(x, -(y*z))`, the same convention `cross` uses), and
the central contract gained one new primitive pair,
`OptimizerUpdaterValues::addMaterialized`/`subMaterialized` (threaded through
`emitOptimizerUpdater`'s template parameter list), used at exactly the
matching call sites and nowhere else -- every other add/sub in the ten
formulas keeps at most one product operand and its artifact's normal
contraction policy. `subMaterialized` composes `addMaterialized` with the
lane's own `negate`, so each lane implements only one new primitive:
NVRTC/PTX's `JitUpdaterTextLane::addMaterialized` realizes both operands then
builds a 2-leaf `ExprGraph` rooted at `kernelspec::materializedSum` (the SAME
`expression()`/table/`decideFmaPairing` path `add`/`sub` already use, so no
new numeric policy is invented); Triton's `TritonUpdaterIRLane::addMaterialized`
replicates `TritonKernelExprLane.cpp`'s own `kexprSum` non-contracting branch
(`__nv_fadd_rn`/`__nv_dadd_rn` via `ExternElementwiseOp`, this lane has no
`TritonExprLane` to delegate to); CPU-MLIR's `CpuUpdaterIRLane::addMaterialized`
and Vulkan's `VulkanUpdaterLane::addMaterialized` are both literally `add()`
unchanged, because CPU-MLIR's `FPOpFusion::Strict` target and this Vulkan
lane's unconditional `vulkanSeparatelyRoundedLoc` tagging already make every
add/sub on those two lanes a separately-rounded boundary with no FMA lookahead
at all.

Admission for these FUSED_LLM rows (`KernelSpecUpdaterScatterRows.h`) is a
pure operand-count/dtype/shape check -- unlike a `BINARY_ELEMENTWISE` row,
these rows carry no `.body()` and so have no `ExprGraph` for admission to walk
at all. There is exactly one `decideFmaPairing` call site in this whole path
(inside `JitUpdaterTextLane::addMaterialized`/`sum()`), so admission and build
cannot disagree the way a body-carrying row's separate admission-time walk
could: the only question is whether that single call ever throws, and once
every two-product sum in `emitOptimizerUpdater` is routed through
`addMaterialized`/`subMaterialized`, it cannot.

Fixing this also surfaced a second, independent bug this change's
materialization would otherwise have unmasked rather than fixed:
`JitUpdaterTextLane`'s `pending_` placeholder map previously erased an entry
on its first `realize()` call, so a value referenced more than once (ada_delta's
`update`, which is both squared for `msdx` and stored as its own role-0
output -- three references, not the two the class's old doc comment accounted
for; nadam's `scaledGrad`, now fed into two separate `addMaterialized` calls
instead of one `sum()`) would recompute from a since-discarded entry on its
second-plus reference, reading a declared-but-never-assigned name. `realize()`
now memoizes the first computed value on the entry instead of discarding it,
so every later reference returns that same value directly: correct by
construction (it is the first value, not a recompute) and strictly cheaper.
This was unreachable before this change because every one of those rows threw
earlier, at its own first unannotated two-product sum, before program order
ever reached the reused value.

Builds, tests, and the DSP regression gate: **NOT RUN** by this change --
syntax-checked only (`check_syntax.py` on all touched CPU/CUDA/Triton/Vulkan
TUs and header-consuming donors, PASS on every backend that compiles them).
See the coordinator's `UpdaterScatterLaneParityTest` rerun (all methods) for
NVRTC/PTX/Triton/CPU-MLIR/Vulkan EMIT and numeric-parity cells across the
eight affected updater kinds at FLOAT and DOUBLE.

## Update (2026-10-30): `fmaPolicy` becomes one shared `LaneTableTraits` field

Decision item 3 above ("Require each participating lane to declare
`NativeFmaPolicy`") was satisfied, but each lane's declaration lived as its
own local constant at its ADD/SUB admission call site (CPU-MLIR's
`cpuSumRejection`/`CpuKernelExprLane.cpp` hardcoded `SEPARATE`; Vulkan's
`vulkanFmaPolicy`/`VulkanLaneMetadata.h` hardcoded `CONTRACT_ONE_PRODUCT`)
rather than through the lane's own registered `LaneTableTraits` (`KernelKind`,
`contractTile`, `nativeRegions`, ... already live there). Two correctly-agreeing
copies today is still two places a future edit to one lane's policy could
silently diverge from this ADR's own policy table above.

`LaneTableTraits` (`KernelTemplates.h`) gained a `NativeFmaPolicy fmaPolicy`
field (default `UNSPECIFIED`) and a `.withFmaPolicy(NativeFmaPolicy)` builder,
next to the existing `.declared(LaneKind)` / `.sizingDataDependentExtents()` /
`.bindingNativeRegionRandomGenerator()` builders. CPU-MLIR is migrated:
`CpuLaneTypeMetadata::traits()` (`CpuKernelExprMetadata.h`) now declares
`.withFmaPolicy(NativeFmaPolicy::SEPARATE)`, and `cpuSumRejection`
(`CpuKernelExprLane.cpp`) reads `CpuLaneTypeMetadata::traits().fmaPolicy`
instead of its own local `NativeFmaPolicy::SEPARATE` literal. Vulkan's
migration (`vulkanLaneTableTraits()` declaring
`.withFmaPolicy(NativeFmaPolicy::CONTRACT_ONE_PRODUCT)`, and
`vulkanFmaPolicy()` reading it back instead of its own
`NativeFmaPolicy::CONTRACT_ONE_PRODUCT` literal) is proposed but not yet
applied -- `VulkanLaneMetadata.h` is owned by the Vulkan lane's own worker;
see that worker's queue for the one-line diff. CUDA/Triton lanes (NVRTC, PTX,
Triton's materialized matmul epilogue scope) are unmigrated for the same
ownership reason and keep their existing local declarations unchanged; this
update does not change any lane's actual admitted policy, only where it is
declared for the two lanes migrated so far.

Builds, tests, and the DSP regression gate: **NOT RUN** by this change --
syntax-checked only (CPU backend; `KernelTemplates.h` is a shared header also
checked against Vulkan/CUDA TUs that include it). The lanes' admitted
`NativeFmaPolicy` values are unchanged, so no new `KernelTwoProductFmaPolicyTest`/
`UpdaterScatterLaneParityTest` cells are expected, but a rerun after a native
build is still required per this ADR's existing validation section before
this update is considered closed.

## Update (2026-10-30): native host builds compile with `-ffp-contract=off`

The SEPARATE lanes (reference, Triton-CPU, CPU-MLIR, OpenVINO, oneDNN Graph,
ACL) were declared bit-identical to native, but native itself was compiled with
the compilers' default contraction: GCC `-ffp-contract=fast`, Clang `=on`. On
any host whose target has an FMA instruction (the `-mfma` AVX2/AVX-512
extensions, `-march=native`, every ARMv8 build) the compiler could fuse an
adjacent `a*b + c` in a native op body into one FMA. That made native round
once where the SEPARATE lane rounds twice, so a lane could differ from native by
an ulp for reasons that had nothing to do with the lane.

Decision (maintainer): native host code is SEPARATE everywhere.
`cmake/CompilerOptimizations.cmake` adds `-ffp-contract=off` to C and C++
compiles for every non-CUDA GNU/Clang build. Explicit `std::fma` calls and
deliberately fused kernels are untouched, because they are written as fused.
CUDA builds keep nvcc's device contraction, matching their CONTRACT_ONE_PRODUCT
lane declarations. The reference lane's per-source `-ffp-contract=off`
(`MainBuildFlow.cmake`) stays, so the lane is protected in CUDA builds too. The
rejected alternative was to keep contraction and declare those builds
CONTRACT_ONE_PRODUCT. That would have made native's arithmetic depend on the
build's `SD_EXTENSION`/`-march`, and every SEPARATE-lane parity test would
have had to become bound-based on those builds.

Cost: one full recompile of the CPU native library the first time (the flag is
part of every host TU's ccache key), plus the loss of implicit FMA in native
host loops. Validation: the CPU batch (`KernelTwoProductFmaPolicyTest`,
`KernelSpecLaneRowParityTest`, `UpdaterScatterLaneParityTest`, the reference
lane's `referenceLaneAgreesWithNative`) runs after the next CPU native build.
