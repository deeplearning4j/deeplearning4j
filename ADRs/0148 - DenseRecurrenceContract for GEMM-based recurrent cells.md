# ADR 0148: DenseRecurrenceContract for GEMM-based recurrent cells

## Status

Partially implemented. `DenseRecurrenceContract` (`libnd4j/include/graph/kernelspec/DenseRecurrenceContract.h`
+ `impl/DenseRecurrenceContract.cpp`) describes `lstmLayer`, `gru`, and `sru`
once, as ordinary `MatmulProgram` GEMM pieces plus `ExprGraph`-driven
gate/cell/state/out/output-combine math (Decision 1). Lane wiring against
that one description is uneven:

| Op | Triton (DSP) | Vulkan (DSP) | NVRTC/PTX | CPU-MLIR | oneDNN (CPU) | Native (always) |
|---|---|---|---|---|---|---|
| `lstmLayer` | admitted; uncapped for `retLastC && retFullSeq`, bounded by `kDenseRecurrenceMaxDim` otherwise | admitted, unconditionally bounded by `kDenseRecurrenceMaxDim` | declined | admitted, same uncapped/bounded split as Triton (shared template) | admitted, `cellClip == 0` only | yes |
| `gru` | admitted, unconditionally uncapped | declined | declined | admitted, unconditionally uncapped (shared template) | admitted, "historical defaults" only (no custom activation/alpha/beta/clip) | yes |
| `sru` | admitted, unconditionally bounded (no uncapped variant exists for this kind on any lane) | declined | declined | declined | no oneDNN consumer | yes |

`kDenseRecurrenceMaxDim = 64` (`DenseRecurrenceContract.h:76`) is the
per-lane compile-time-unrolling bound. It is no longer an unconditional
ceiling: a runtime-loop mechanism shared by every lane through
`emitDenseRecurrenceTemplate<Lane>` (`DenseRecurrenceTemplates.h`) lifts it
for `gru` (always) and for `lstmLayer`'s `retLastC && retFullSeq` output
subset, on whichever lane has adopted that template (Triton and CPU-MLIR
today; Vulkan has not). See Decision 4 for the eligibility rule and Decision
7/8 for exactly which lane x op combinations still stay bounded or declined.

Extends the KernelSpec/contract architecture used by `RecurrentScanContract`
and the emitter-DSL work in ADR-0137/ADR-0139; does not modify either.

## Context

`gru`, `lstmLayer`, and `sru` all need a per-timestep GEMM against a dense
recurrent weight matrix (`h_t @ Wh`, in addition to the input projection
`x_t @ Wx`), fused with elementwise gate/cell/output activations and a
sequential carry of hidden/cell state across timesteps. `RecurrentScanContract`
(the existing KernelSpec contract for scan-style recurrences) models a pure
elementwise-per-step scan with no embedded GEMM, so it cannot describe these
ops — admitting them under `RecurrentScanContract` would silently drop the
recurrent-weight contribution. A new contract is required so that the DSP
lanes (Triton, Vulkan) and the CPU oneDNN platform can each admit and lower
these ops correctly, or decline cleanly, rather than falling back to native
op-by-op execution with no indication that a platform gap exists.

The native ops being covered:

- `lstmLayer` (`generic/nn/recurrent/lstmLayer.cpp`): full gate/cell/output-
  activation parameterization plus optional cell clipping.
- `gru` (`generic/nn/recurrent/gru.cpp`): inputs `x[time,bS,nIn]`,
  `hI[bS,nOut]`, `Wx[nIn,3*nOut]`, `Wh[nOut,3*nOut]`, `b[3*nOut]`, optional
  `bRc[nOut]`, optional per-example `seqLen`; `B_ARG(0)` = `linearBeforeReset`
  (default `true`); `validGruParameters` requires `block.numI() == 0 &&
  block.numT() == 0` ("historical defaults": reset/update = sigmoid,
  candidate = tanh, no clip) whenever custom activation/clip parameters are
  absent. Native CPU gate layout in `Wx`/`Wh`/`b` is `[reset, update, cell]`
  (`helpers/impl/gru.cpp`), and the per-step formula differs materially by
  `linearBeforeReset`:
  - `true`: `zc = x·Wxc + bc + r*(hI·Whc + bRc)`
  - `false`: `zc = x·Wxc + bc + (r*hI)·Whc + bRc`
  - both: `h = (1-u)*c + u*hI`
- `sru`: admitted on Triton only today (Decision 8); the contract is written
  generally enough that admitting it on another lane needs no contract
  revision, only that lane's own consumer-side kind dispatch.

## Decision

1. **`DenseRecurrenceContract` / `DenseRecurrenceProgram`**
   (`libnd4j/include/graph/kernelspec/DenseRecurrenceContract.h` +
   `impl/DenseRecurrenceContract.cpp`). `describeLstmLayer`/`describeGru`/
   `describeSru` each build their GEMM pieces as ordinary
   `ContractTemplates.h` `MatmulProgram` values via `matmulGemmProgram(1.0,
   0.0, accType)` — `inputProjection` (always), `recurrentProjection`
   (`hasRecurrentProjection`, lstmLayer/gru), `candidateRecurrentProjection`
   (`hasCandidateRecurrentProjection`, gru `linearBeforeReset == false`
   only, with a `leftPrologue = gateGatedLeftPrologue()` for the `r*h`
   gating) — the *contract* has never hand-written a GEMM. Bias is never
   folded into these GEMM programs (alpha=1, beta=0, no epilogue); it is
   lane-structural, added once by whichever lane consumes the program,
   matching native's own `MmulHelper` + separate bias-add order exactly.
   Gate/cell/state/out/output-combine math is `ExprGraph`-driven
   (`gateActivation`, `cellActivation`, `stateCombine`, `outActivation`,
   `outputCombine`), with the exact per-kind input bindings documented in
   `DenseRecurrenceProgram`'s own field comments and verified against
   native source. `kDenseRecurrenceMaxDim = 64` is the shared per-lane
   *unrolling* bound — see "Remaining work" for exactly which combinations
   it still bounds and what lifting them needs.

2. **Lane admission, current state.** Triton admits `LSTM_LAYER`, `GRU`,
   and `SRU`. Vulkan admits `LSTM_LAYER` only. CPU-MLIR admits
   `LSTM_LAYER`, `GRU`, and `SRU` through the same shared
   `emitDenseRecurrenceTemplate<CpuScalarLane>` Triton's `TritonScalarLane`
   instantiation uses (Decision 6), so it inherits Triton's uncapped/bounded
   split with no lane-specific admission code. NVRTC and PTX admit nothing
   (Decision 9). The contract itself reports `supported()` for every kind on
   every lane; every gap below is in a lane's own consumer code
   (`TritonDenseRecurrenceProgram.{h,cpp}`, `CpuDenseRecurrenceProgram.cpp`,
   `VulkanOpLowerings.cpp`/`VulkanSegmentRecorder.cpp`), not the contract.

3. **The per-step GEMM is still a scalar multiply-accumulate loop in every
   current lane consumer, not an invocation of the embedded
   `MatmulProgram`/`MatmulContract` lane machinery.** This is a lane-consumer
   gap, not a contract gap (Decision 1): `DenseRecurrenceProgram.inputProjection`/
   `recurrentProjection`/`candidateRecurrentProjection` are real
   `MatmulProgram` values, but `TritonDenseRecurrenceProgram.cpp`'s
   `gateLinearAt`/`xSideAt`/`hSideAt` lambdas, `CpuDenseRecurrenceProgram.cpp`'s
   equivalent, and `VulkanOpLowerings.cpp`'s equivalent all recompute the
   same contraction by hand rather than routing through `MatmulContract`'s
   lane machinery (`tt.dot` / `MatmulProgramKind::TILED_DOT`) or a hoisted,
   plan-owned-scratch GEMM. Triton's embedded GEMM accumulators route
   through an `applyGemmEpilogue` helper that walks `MatmulProgram::epilogue`
   through the same scalar `evalGraph` evaluator every other `ExprGraph`
   field on this contract (`gateActivation`, `cellActivation`,
   `stateCombine`, ...) already goes through, instead of a hand-rolled
   alpha=1/beta=0 assumption. Every embedded program on this contract is
   alpha=1/beta=0 today (`DenseRecurrenceContract.cpp`'s own
   `matmulGemmProgram(1.0, 0.0, accType)` calls for all three kinds), so this
   is presently a value-preserving no-op either way, but a future
   non-identity scale/bias on these embedded programs is honored
   automatically instead of silently dropped, and the helper throws (never
   silently truncates) if a program ever grows extra accumulators or reduce
   passes this per-element walk cannot bind — the same precondition
   `emitMatmulEpilogue` enforces for its own (tensor-typed) consumption of
   the identical field. Re-pointing the per-timestep GEMM at a tiled,
   whole-buffer `emitMatmulKernel`/`TILED_DOT` lowering is open, unbuilt
   work (see "Remaining work").

4. **Uncapped runtime-loop mechanism (`DenseRecurrenceTemplates.h`).** The
   root cause of `kDenseRecurrenceMaxDim`: MLIR's `scf::ForOp` `iter_args`
   are a fixed, statically-known-count tuple of SSA scalars — there is no
   way to dynamically index `iter_args[h]` for a runtime loop variable `h`.
   A lowering that threads per-hidden-unit state (`h_0..h_{H-1}`, and for
   `lstmLayer`, `c_0..c_{H-1}`) through exactly that many `iter_args`, built
   by a host-side C++ loop over `h`, necessarily produces `O(hiddenSize)`
   (or `O(hiddenSize^2)` for the GEMM contractions) compile-time-unrolled
   IR — hence the cap, and hence why removing it generically requires state
   to live in addressable memory instead of SSA.

   `denseRecurrenceUncappedLiftable(contract)` (`DenseRecurrenceContract.h`/
   `.cpp`) is the one eligibility predicate consulted at three sites that
   can never drift apart (admission == build, ADR-0141): both
   `isTritonMappable` overloads in `TritonIRBuilder.cpp` (the `NDArray*`-based
   admission path and the shape-info-only path used when no live array
   exists yet), the defensive re-check immediately before
   `lowerTritonDenseRecurrence` in `TritonIRBuilder_module.cpp`, and
   `emitDenseRecurrenceTemplate<Lane>`'s own internal build-time check.
   Above `kDenseRecurrenceMaxDim`, an eligible row takes a genuine *runtime*
   `scf::ForOp` path (`kDenseRecurrenceOverCap`, computed once from
   `hiddenSize`/`inputSize`) whose emitted IR is `O(1)` regardless of
   `hiddenSize`/`inputSize`, instead of unrolling, expressed purely in terms
   of lane primitives present on both `CpuScalarLane` and `TritonScalarLane`
   (`constant`, `load`/`store`, `address`, `loop`, `parallelLoop`,
   `equal`/`select`, `castF`, the `addF`/`subF`/`mulF`/`divF`/`zeroF`
   family):
   - **`gru`: unconditionally eligible.** Its one output (`hSeqOut`) is
     always present and holds the full `h` sequence, so every `h`'s
     `Wh`-contraction reads `h_{t-1}` straight back out of
     `hSeqOut[t-1,...]` (or `hInit` at `t==0`) — a structurally different,
     frozen slot from the one the current timestep writes (`hSeqOut[t,...]`),
     so there is no read/write aliasing hazard and no new buffer is needed.
     The one real cost: `linearBeforeReset == false`'s candidate gate needs
     the *full* `r` vector (every `k`, not just `k == h`) for its
     `(r*hPrev)@Whc` contraction, and with no array left to cache `r` in,
     `rAtDyn` recomputes `r_k` from scratch on demand — a genuine
     `O(hiddenSize)` -> `O(hiddenSize*(hiddenSize+inputSize))` regression for
     that one sub-variant's candidate gate specifically. `linearBeforeReset
     == true` and both `r`/`u` gates themselves are unaffected.
   - **`lstmLayer`: eligible only when `retLastC && retFullSeq`**
     (`contract.hasLastC && contract.outSlot != -1`). Unlike `gru`,
     `lstmLayer`'s cell state (`c`) has no sequence output to read previous-
     timestep values back out of — the fix reuses the op's own `cLast`
     output buffer as a *rolling* per-`h` scratch (read-then-overwrite the
     same slot) for `c_{t-1}`, safe only because LSTM's cell-state update is
     purely element-wise in `h` (no cross-`h` mixing, unlike `h_prev`'s `Wh`
     contraction, which needs every `h`'s *old* value within one timestep —
     rolling `hLast` the same way would be a correctness bug). `h_{t-1}` is
     sourced the same hazard-free way as `gru`, from `hSeqOut[t-1,...]`,
     which is why `retFullSeq` is required even when only `retLastC` was
     asked for; `hLast`, when also requested, is filled by one extra
     post-loop copy from `hSeqOut[seqLen-1,...]` rather than rolled in
     place. A `retFullSeq`-only row (no `retLastC`) has no backing buffer
     for `c` at all and stays on the bounded, compile-time-unrolled path.

   Three combinations stay bounded today: `lstmLayer` with `retFullSeq` but
   not `retLastC` (no backing buffer for `c_{t-1}` at all — lifting it needs
   either a new plan-owned `[batchSize, hiddenSize]` scratch buffer for `c`
   alone, or extending the `cachedGridReduceScratchDevice`/
   `cachedGridReduceTicketDevice` family (ADR-0146) beyond its documented
   single-op/single-output invariant); and both of Vulkan's admitted
   combinations, because Vulkan has not adopted this mechanism at all
   (Decision 7). Every one of these declines with a specific reason at
   admission, never a silent truncation or wrong answer.

5. **Triton: one collapsed entry point.** `TritonDenseRecurrenceProgram.h`
   declares a single `lowerTritonDenseRecurrence` covering `LSTM_LAYER`/
   `GRU`/`SRU`, taking every operand by name (`x`, `wx`, `wh`, `bias`,
   `bRc`, `hInit`, `cInit`, `hSeqOut`, `hLastOut`, `cLastOut`, `cSeqOut`,
   each as an `NDArray*` + `mlir::Value` pair) plus
   `seqLen`/`batchSize`/`inputSize`/`hiddenSize`/`accTy`/`storageTy`/`reason`,
   and calls `emitDenseRecurrenceTemplate<TritonScalarLane>` directly — the
   same shape `CpuDenseRecurrenceProgram.cpp` uses for every kind. The
   file's `evalGraph`/`Lane`/`kexpr*`/`denseRecurrenceTritonTable()`
   infrastructure (the `ExprGraph` -> MLIR interpreter for
   gateActivation/cellActivation/stateCombine/outActivation/outputCombine)
   is shared across every kind and lives in this one file.
   `TritonIRBuilder_module.cpp`'s `DENSE_RECURRENCE` case resolves every
   named operand via the same by-name `resolveArr`/`getSlotArgPtr` pattern
   for all three kinds and calls the one collapsed entry point.

   `TritonScalarLane` carries the two primitives the runtime-loop path
   (Decision 4) needs beyond the bounded path: `castF`
   (`TritonLinalgLane.h`) is a general bit-width widen/narrow table
   (HALF/BFLOAT16 = 16 bits, DOUBLE = 64, default = 32), matching
   `CpuScalarLane.h`'s own `castF` exactly; `equal`/`select` match
   `CpuScalarLane.h`'s pre-existing set (only the two the runtime-loop path
   actually calls, not the full comparison family).

   `GRU`'s Triton pointer layout: `[x, Wx, Wh, bias, hInit, bRc?]`
   basePointers, `[hSeqOut]` single outputPointers — `gru`'s bias/hInit are
   never optional, and it has exactly one, always-full-sequence output,
   unlike `lstmLayer`'s fully-optional bias/hInit/cInit and three-way output
   selection. Reset/update gates (`r`, `u`) are always single-pass per
   hidden index `h` (no cross-`h` dependency); the candidate gate branches
   on `program.hasCandidateRecurrentProjection` exactly as `describeGru`
   sets it: `linearBeforeReset == true` is single-pass (`zc = xcSide +
   r_h * hcSideRaw`, `hcSideRaw` the *ungated* `hPrev·Whc + bRc`);
   `linearBeforeReset == false` is **two-pass** within the same `scf.for`
   time-step iteration, because native's `(r*hI)·Whc` contracts `r_k` over
   *every* `k`, not just `k == h` — pass 1 resolves `r`/`u` for every `h`,
   pass 2 computes the candidate gate (gating `hPrev` by the now-complete
   `r` vector before the `Whc` contraction) and the state combine.

   `TritonDenseRecurrenceProgram.{h,cpp}` must be present in
   `libnd4j/blasbuild/cuda/compile_commands.json` to compile into a CUDA
   build at all: `libnd4j/cmake/MainBuildFlow.cmake`'s `file(GLOB_RECURSE
   GRAPH_SOURCES ./include/graph/*.cpp)` has no `CONFIGURE_DEPENDS`, so a
   new `.cpp` under `include/graph/` is picked up only the next time CMake's
   configure step re-runs the glob — a fresh CMake reconfigure (e.g.
   touching a CMakeLists/cmake file) is required once after adding such a
   file, before an existing build directory will link it in.

6. **CPU-MLIR needs no kind-specific code.** `CpuDenseRecurrenceProgram.cpp`
   only binds a `DenseRecurrenceOperands<CpuScalarLane>` by name and calls
   `emitDenseRecurrenceTemplate<CpuScalarLane>` unconditionally for every
   `DenseRecurrenceOpKind`, with no kind-based decline and no per-kind
   algorithm code. Because the uncapped mechanism (Decision 4) lives inside
   the one shared template rather than in Triton-specific code, CPU-MLIR's
   `gru` rows (unconditionally) and `lstmLayer` rows with `retLastC &&
   retFullSeq` above `kDenseRecurrenceMaxDim` succeed with the identical
   eligibility rule Triton uses and zero lane-specific code — the
   architecture's "one op table, one set of math declarations, multiple
   backends compiling their own graphs" goal paying for itself: a
   template-level fix benefits a second lane automatically.

7. **Vulkan: `LSTM_LAYER` only, unconditionally bounded.**
   `lowerVulkanDenseRecurrence` (`VulkanOpLowerings.cpp:2080` onward) is
   `lstmLayer`-hardcoded end-to-end — its own error strings say
   "dense-recurrence lstmLayer needs..." and its input/output-count
   assertions assume exactly the `lstmLayer` 3-or-6-input, 1-to-3-output
   layout, with no `kind` dispatch. It has not adopted the uncapped
   runtime-loop mechanism (Decision 4); every admitted row is
   unconditionally bounded by `kDenseRecurrenceMaxDim`.
   `vulkanDenseRecurrenceContractForSlot` (`VulkanSegmentRecorder.cpp`,
   around line 4140) declines any `program.kind != LSTM_LAYER`, so `GRU`
   and `SRU` are not admitted on this lane at all. It builds a `gpu.launch`
   with grid = `batchSize` and a `scf.for` over `seqLen` carrying
   `[h_0..h_{H-1}, c_0..c_{H-1}]` as `iter_args`, C++-unrolling the 4 LSTM
   gates per hidden unit. All ops used (`mlir::arith`, `mlir::math`,
   `gpu.launch`, `scf.for`) are pure MLIR with no CUDA/Triton dependency, no
   host round trips, and no synchronous APIs.

   Attribute-stamping contract: because `VulkanSegmentRecorder` records
   MLIR module text at trace time and `VulkanOpLowerings` lowers it in a
   separate pass with no access to the original `NativeSlot`/`SlotArgs`
   (destroyed once the recording slot is released), every value
   `DenseRecurrenceProgram` resolves at record time is serialized into MLIR
   attributes rather than recovered from the native slot during lowering.
   `VulkanSegmentRecorder.cpp`'s `DENSE_RECURRENCE_LSTM` case stamps:
   - `nd4j.dense_recurrence_flags` (`i64`): a 19-bit packed bitmask — bit0
     `hasBias`, bit1 `hasInitH`, bit2 `hasInitC`, bit3 `wantFullSeq`, bit4
     `wantLastH`, bit5 `wantLastC`, bit6 `hasCellClip`, bits7-10 `gateAct`,
     bits11-14 `cellAct`, bits15-18 `outAct`.
   - `nd4j.dense_recurrence_scalar0`..`scalar6` (`f64` each, via the shared
     `mlirF64AttributeLiteral` helper): `gateScalars[0..1]`,
     `cellScalars[0..1]`, `outScalars[0..1]`, then `cellClip` (0.0 when
     `hasCellClip` is false).

   `lowerVulkanDenseRecurrence` reads these back via
   `readDenseRecurrenceFlags`/`readDenseRecurrenceScalar`, and rebuilds the
   five activation/combine `ExprGraph`s it needs through the public
   `denseRecurrenceActivation()` entry point (Decision 12) plus two small
   mirrored formulas (`lstmLayerStateCombine`, `lstmLayerOutputCombine`) —
   it never re-derives activation semantics independently of what Triton's
   lane already established, and never reconstructs a fake `NativeSlot`.

   Extending this lane to `GRU` needs: (1) accepting `GRU` in the admission
   check, plus the same rank-2-or-3 `Wh` admission fix Triton applies
   (`gru`'s native `Wh` is unconditionally rank 2, `[nOut, 3*nOut]`); (2) a
   second flags word (or a widened existing one) plus a `bRc` operand slot
   in the carrier stamping, since the current 19-bit scheme has no room for
   `numGates` (3 vs. 4), a `linearBeforeReset` bit, or a `bRc` presence
   bit/pointer; (3) a `GRU` branch in `lowerVulkanDenseRecurrence` mirroring
   Triton's structure (Decision 5) — the per-step formula is lane-independent
   and already fully worked out there, translated to
   `memref.Load/StoreOp` + `scf.for`/`gpu.launch` instead of `tt.load`/
   `tt.store` + Triton's `scf.for`. None of this is implemented. `SRU` on
   Vulkan is additionally blocked on the open GEMM+scan composition question
   in Decision 8.

8. **`sru`: Triton-only, unconditionally bounded.** `describeSru` already
   returns a fully `supported()` program (same as `lstmLayer`/`gru`), so the
   contract-level work is done; `sru` has no backing sequence buffer the
   runtime-loop mechanism (Decision 4) could roll through, so it has no
   uncapped variant on any lane by design, not as a gap.
   `lowerTritonDenseRecurrence`'s `SRU` branch resolves `sru`'s distinct
   operand set (`x`/`Wx`/`bias`/`cInit`, with `describeSru` reusing the
   `hISrc` slot generically for `sru`'s `c0`/`hSeqOut`/`cSeqOut`) and
   instantiates the same shared `emitDenseRecurrenceTemplate<TritonScalarLane>`
   every other kind uses against this file's own pre-existing `evalGraph`/
   `denseRecurrenceTritonTable()` — no per-cell math was hand-written outside
   the shared template. `TritonIRBuilder.cpp`'s two `isTritonMappable`
   overloads and `TritonIRBuilder_module.cpp`'s `DENSE_RECURRENCE` case admit
   `sru` bounded only (`inputSize <= kDenseRecurrenceMaxDim`, rank-3 `x`
   required). Vulkan, NVRTC, PTX, and CPU-MLIR admit no `sru` kind yet;
   extending any of them is new per-lane kind-dispatch work, not a contract
   change.

   `sru`'s cleanest admission path on the remaining lanes is probably not a
   third `DenseRecurrenceOpKind` branch inside each lane's consumer at all,
   but a composition at the `DynamicShapePlanCompiler` DAG level: one
   `MatmulContract`-admitted input-projection slot (`sru` has no recurrent
   weight matrix, unlike `lstmLayer`/`gru`) feeding one
   `RecurrentScanContract`-admitted scan slot — `sru`'s natural
   decomposition, "one GEMM plus an elementwise recurrence," is exactly what
   `RecurrentScanContract` already models. Whether the compiler can already
   express "slot A's dense output feeds slot B's scan input" across two
   different KernelSpec contracts in sequence is an open question; Triton's
   own `sru` admission took the direct per-kind-branch route instead of
   waiting on it, so the composition question now gates only
   Vulkan/NVRTC/PTX/CPU-MLIR's `sru` coverage, not Triton's.

9. **NVRTC/PTX have zero `DENSE_RECURRENCE` coverage at any kind.**
   `graph/gpu/NvrtcKernelExprLane.h` and `graph/gpu/PtxKernelExprLane.h` have
   no `KernelCategory`-aware admission logic at all (neither references
   `KernelCategory` or `FUSED_LLM` anywhere). There is no NVRTC/PTX consumer
   file analogous to `TritonDenseRecurrenceProgram.cpp`/
   `CpuDenseRecurrenceProgram.cpp` for any of the three ops, so admitting
   any kind there is new lane work from zero (a new lowering file per lane,
   following the contract -> program -> pointer-layout pattern Decisions
   1/5/6 establish), not an admission-gap fix.

10. **CPU oneDNN consumer.** A dedicated, from-scratch `gru` layer binding
    (`platform/mkldnn/gru.cpp`), added alongside — not replacing — the
    existing `gruCell`/`gruMKLDNN` binding, which targets a different,
    single-timestep native op:
    - `gruGatePermuteColumns` builds a column-block-permuted copy of
      `Wx`/`Wh`, converting native's `[reset, update, cell]` gate-column
      order to oneDNN's documented GRU gate order, `[update, reset, cell]`
      (`dnnl_types.h`: `dnnl_ldigo` for GRU is "update, reset and output
      gate"; LSTM's `[input, forget, candidate, output]` already matches
      native and needs no permutation).
    - `gruLayerMKLDNN` dispatches to `dnnl::lbr_gru_forward` when
      `linearBeforeReset == true` and `dnnl::gru_forward` (vanilla) when
      `false`, because the two formulas place `bRc` at different points
      relative to the reset gate: LBR's bias formula (`c_t = tanh(W_c·x_t +
      b_cx + r_t*(U_c·h_{t-1} + b_ch))`) places it inside the `r_t`-gated
      term with its own 4th bias slot — matching native's
      `linearBeforeReset == true` branch exactly, with `b_ch = bRc` — while
      native's `linearBeforeReset == false` branch adds `bRc` at the same
      point as the candidate bias `bc`, so it folds losslessly into vanilla
      GRU's 3rd (candidate) bias block (`bc_combined = bc + bRc`), with no
      4th bias slot needed. A discarded `dst_iter` scratch buffer is
      allocated and freed because native `gru` has no last-state output
      argument but oneDNN's GRU primitive requires a `DST_ITER` destination.
    - `PLATFORM_IMPL(gru, ENGINE_ONEDNN)` / `PLATFORM_CHECK(gru,
      ENGINE_ONEDNN)`, registered via `DECLARE_PLATFORM(gru, ENGINE_ONEDNN);`
      in `platform/mkldnn/mkldnnUtils.h`. `PLATFORM_CHECK` admits **only**
      native's "historical defaults" path: declines whenever `hasSeqLen`,
      or `block.numI() != 0`, or `block.numT() != 0` (i.e. declines any
      custom activation/alpha/beta/clip request, since oneDNN's GRU
      primitives hard-code sigmoid/tanh gates with no clip), and requires
      FLOAT32 across all present operands and the expected `x` rank-3 /
      `hI` rank-2 shapes. This mirrors `validGruParameters`'s own admission
      condition in the native op, so the platform never admits a
      configuration whose semantics it cannot reproduce.

    `lstmLayer`'s oneDNN `cellClip == 0` restriction is a genuine
    vendor-capability limit, verified directly against the vendored C API
    (`onednn_external/src/oneDNN-3.8.1/include/oneapi/dnnl/dnnl.h`), not just
    the `dnnl.hpp` C++ convenience wrapper: `dnnl_lstm_forward_primitive_desc_create`'s
    full signature (`dnnl.h:2879-2893`) — `engine, prop_kind, direction,
    src_layer_desc, src_iter_desc, src_iter_c_desc, weights_layer_desc,
    weights_iter_desc, weights_peephole_desc, weights_projection_desc,
    bias_desc, dst_layer_desc, dst_iter_desc, dst_iter_c_desc, unsigned
    flags, const_dnnl_primitive_attr_t attr` — has no clip parameter at any
    level: `flags` is documented "Unused" (`dnnl.h:2875`), and `attr`
    (generic primitive post-ops) has no per-timestep internal-state-clamp
    post-op (`dnnl_types.h`'s `dnnl_eltwise_clip`/`dnnl_eltwise_clip_v2` are
    standalone elementwise *output* post-ops, not something wired into the
    recurrence's own per-timestep cell-state update). Since native's
    `cellClip` clamps the cell state *inside* every timestep before it feeds
    the next one (`lstmLayerStateCombine`: `c = clamp(f*cPrev + i*g, -clip,
    clip)`), there is no C-API construct — not `flags`, not `attr`, not a
    different primitive — to reproduce this at the oneDNN version this repo
    vendors. `platform/mkldnn/lstmLayer.cpp`'s `PLATFORM_CHECK` (the
    `req.expectEq(cellClip, 0)` check) and `PLATFORM_IMPL` (the
    `REQUIRE_TRUE(cellClip == 0, ...)` check) both carry this citation
    inline. The native (non-oneDNN) path already runs `lstmLayer` correctly
    for any `cellClip` value; this decline routes there, which is correct
    behavior, not a workaround.

11. **Native parity audit (current decline inventory).** `gru`'s per-gate
    pre-activation clip (native's `gruActivate`, `helpers/impl/gru.cpp:144-148`,
    clips the combined `[r,u]` block and the candidate `zc` elementwise with
    the same `clamp(x,-y,y)` op `lstmLayer`'s own `stateCombine` clip already
    models) is wired, not declined: `describeGru` reads `clip`/`hasClip`
    from `T_ARG(0)` (gru's own `clip < 0` == absent sentinel, distinct from
    `lstmLayer`'s sentinel-0 convention) and threads it through
    `gruGateActivationGraph(gateAct, hasClip)` and the `hasClip`-aware
    `gruCellActivation{Not,}LinearBeforeReset` overloads, each prepending
    the clip bound to `gateScalars`/`cellScalars` when present; every lane's
    generic `evalGraph(..., program.gateActivation/cellActivation,
    program.gateScalars/cellScalars)` call consumes the resulting scalars
    vector with no hardcoded knowledge of its length or meaning, so no lane
    code needed to change for this closure. The remaining open declines in
    `impl/DenseRecurrenceContract.cpp`: `dataFormat`, `directionMode`
    (`lstmLayer`, non-`FORWARD` modes — `BIDIR_SUM`/`BIDIR_CONCAT`/
    `BIDIR_EXTRA_DIM`), `hasSeqLen` (`lstmLayer` and `gru`), `peephole`
    (`lstmLayer`), and dropout mask (`sru`). Widening any of these needs new
    `ExprGraph`/epilogue wiring in each lane's own consumer file, unlike the
    clip closure, which needed none.

12. **Activation-equation single-sourcing
    (`denseRecurrenceActivation`, `impl/DenseRecurrenceContract.cpp`).**
    Every `DenseRecurrenceActivationId` case binds the same named equation
    function (`KernelSpecBuiltinRegistration.h`) its native functor's own
    standalone KernelSpec row binds, with operands substituted from this
    contract's own `ExprGraph`/scalar base — never a second statement of the
    functor's math: `sdTanh`/`relu`/`sigmoid`/`hardSigmoid`/`softplus` for
    TANH/RELU/SIGMOID/HARD_SIGMOID/SOFTPLUS, and `affineEquation`/
    `leakyReluEquation`/`thresholdedReluEquation`/`scaledTanhEquation`/
    `eluEquation`/`softSignEquation` for AFFINE/LEAKY_RELU/
    THRESHOLDED_RELU/SCALED_TANH/ELU/SOFTSIGN. `eluEquation`/`expm1Equation`
    carry the HALF overflow->65504 cap `sd_exp`/`sd_expm1` need; because
    `denseRecurrenceActivation` calls them instead of a bare `sdExpm1`, that
    cap applies uniformly to every lane's dense-recurrence ELU path with no
    lane-local clamp in either `TritonDenseRecurrenceProgram.cpp` or
    `VulkanOpLowerings.cpp`'s `ExprLaneTable`s — both already map every
    `ExprOp` (`INPUT`, `CONST_F`, `SCALAR_PARAM`, `ADD`, `SUB`, `MUL`, `DIV`,
    `NEG`, `ABS`, `SELECT`, the `CMP_*` family, `MIN`, `MAX`, `EXP`, `LOG`,
    `EXPM1`, `TANH`, `STORAGE_ROUND`) every bound equation decomposes into,
    so no new lane primitive was needed. `gruActivate`
    (`helpers/impl/gru.cpp:144`) delegates to the same native
    `lstmLayerActivation` function `lstmLayer` uses — there is no separate
    GRU-native activation switch to audit independently.

## Remaining work

1. `kDenseRecurrenceMaxDim` still bounds `lstmLayer` rows with `retFullSeq`
   but not `retLastC` (Decision 4), and both of Vulkan's admitted
   combinations (Decision 7).
2. The per-timestep GEMM is a scalar multiply-accumulate loop in every lane
   consumer, not routed through `MatmulContract`'s tiled-dot lane machinery
   (Decision 3).
3. `sru` is Triton-only; Vulkan/NVRTC/PTX/CPU-MLIR need either per-lane kind
   dispatch or the `MatmulContract`+`RecurrentScanContract` composition
   route (Decision 8).
4. Vulkan has not adopted `GRU`, `SRU`, or the uncapped runtime-loop
   mechanism (Decision 4/7).
5. NVRTC/PTX have zero coverage of any kind (Decision 9).
6. `ContractScratchRequest` (`ContractTemplates.h`) — the one generic
   plan-owned-scratch request any `KernelSpec`-derived program can
   populate, instead of a third named `*ScratchBytes` field alongside
   `gridReduceScratchBytes` (ADR-0146) and `poolArgmaxScratchBytes` — is
   declared (`slotCount`, `elementsPerSlot`, `dtype`, `needed()`,
   `totalElements()`) and populated by `DenseRecurrenceContract.cpp`
   (`LSTM_LAYER=2, GRU=1, SRU=1` slots, one per `[batchSize, hiddenSize]`-
   shaped rolling state buffer each kind would need beyond what its own
   output arrays already provide), but no lane reads
   `elementsPerSlot`/`totalElements()` yet — the declaration exists,
   consumption does not. It is allocated, per ADR-0139, outside graph
   capture and owned by the plan instance, the same invariant
   `gridReduceScratchBytes` follows.
7. `BIDIR_SUM`/`BIDIR_CONCAT`/`BIDIR_EXTRA_DIM` direction modes and the
   `T2NS` data format are not covered by the lane-pinned parity tests —
   both change weight-tensor shapes, not just an axis permutation the way
   `NTS`/`NST` are.

## Compatibility and validation

No existing admitted configuration changes behavior as lane coverage grows:
`RecurrentScanContract` is untouched, the single-step `gruCell`/`gruMKLDNN`
binding is untouched, and `lstmLayer`'s oneDNN admission set is unchanged
(Decision 10). Every lane declines cleanly outside its documented scope (no
`THROW`, no silent native fallback — it simply does not admit); any
post-admission build failure on any lane raises
`THROW_EXCEPTION`/`op.emitOpError` per ADR-0141, never a silent fallback to
native execution.

### Tests

`platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/DenseRecurrenceLaneParityTest.java`
drives `lstmLayer` x `gru` x `sru` across all five
`DenseRecurrenceContract`-targeted `LaneUnderTest` lanes (`TRITON`, `NVRTC`,
`PTX`, `VULKAN`, `CPU_MLIR`), dtype (`FLOAT`/`DOUBLE`/`HALF`), hidden sizes
crossing the cap, every `lstmLayer` output combination, and the feature axes
from Decision 11 (dataFormat, direction, peephole, seqLen, cellClip) — every
cell checked against the typed native op (`LSTMLayer`/`GRU`/`SRU`) through an
`OpContext` with `allowHelpers(false)`, never a hand-derived value.
`provenLstmLayerLane`/`provenGruLane`/`provenSruLane` gate the *strict*
`LaneUnderTest.assertEmittedInLane` compiled-lane proof to exactly the
lanes/combinations Decisions 4/6/8 establish as eligible (Triton and
CPU_MLIR for `lstmLayer`'s uncapped-eligible subset; Triton and CPU_MLIR for
`gru`, unconditionally; Triton and CPU_MLIR for `sru`'s bounded cells) —
every other cell, including every uncapped-ineligible cell and every
NVRTC/PTX/VULKAN cell, is still run and checked for numeric correctness
against native, just without the stricter lane-compiled assertion, since a
declined admission must fall back to native transparently per ADR-0141,
never silently wrong. `nativeGruClip`/`testGruClipTritonLane`/`gruClipCases`
cover Decision 11's clip closure: hidden sizes `{32, 64, 65, 128, 257}`
crossed with `linearBeforeReset ∈ {true, false}`, always with a non-null
recurrent bias and `clip = 0.5`, straddling `kDenseRecurrenceMaxDim` to
prove the closure holds on both the compile-time-unrolled and the
runtime-loop side of that boundary. `gruCandidateActivationHalfEdgeCases`/
`testGruCandidateActivationEdgeCasesLaneParity` cover Decision 12's
activation-equation single-sourcing: the ELU/expm1 cancellation regime
(tiny/negative-half/deep-clamp preactivations in FLOAT), HALF-storage
rounding for ELU (including the positive-preactivation boundary where the
identity branch must stay exact), SoftSign (`storageRound(1 + |x|)`
observable at a magnitude where HALF's mantissa cannot represent the sum's
fractional part), and LeakyReLU (an alpha not exactly representable in
half). Deliberately not covered: `BIDIR_SUM`/`BIDIR_CONCAT`/
`BIDIR_EXTRA_DIM` direction modes and the `T2NS` data format (Remaining
work item 7).

`platform-tests/.../DenseRecurrenceTemplateLaneParityTest.java`, restricted
to `LaneUnderTest.CPU_MLIR`/`LaneUnderTest.TRITON`, covers bounded and
over-cap hidden sizes crossed with `FLOAT`/`HALF`/`BFLOAT16`, every
`lstmLayer` `retFullSeq`/`retLastH`/`retLastC` combination the Decision 4
eligibility rule discriminates between, every bias/hInit/cInit presence
permutation for `lstmLayer`, `gru` with/without the optional recurrent bias,
and `sru` bounded/over-cap, with the same strict-proof-vs-correctness-only
split as above (gated by a `provenLane` helper mirroring
`denseRecurrenceUncappedLiftable`, and a `dtypeAdmittedByLane` helper
mirroring `CpuDenseRecurrenceProgram.cpp`'s FLOAT32/DOUBLE-only gate for
CPU-MLIR).

`DenseRecurrenceLstmLayerLaneParityTest.java` and
`GruOneDnnLayerParityTest.java` cover the Vulkan `DENSE_RECURRENCE_LSTM`
lowering and the oneDNN `gru`/`lstmLayer` platforms respectively.

### Single-source audit

`tools/agent-workflow/kernelspec_single_source_audit.py check` tracks
per-lane-file op-table growth (`opname`/`const`/`dupconst`/`composite`/
`recipe` counts) to catch a lane quietly restating math the shared
contract/equation layer already states.
`TritonDenseRecurrenceProgram.cpp`'s `denseRecurrenceTritonTable()` rejects
the six `ExprOp`s this lane's narrow primitive set (arithmetic/compare/
select/exp/tanh) never maps or composes (`LGAMMA`/`DIGAMMA`/`POLYGAMMA`/
`BOUNDED_LOOP`/`IGAMMA`/`IGAMMAC`) via
`ExprLaneTable<Lane>::rejectRemaining(const char* reason)`
(`KernelExprEmitter.h`) rather than six inline `t.reject(ExprOp::<NAME>,
...)` calls — `rejectRemaining` derives "everything else" from the table's
own `.map()` chain state (ADR-0141, "admission == build") instead of a
maintained name list, so no lane needs to keep a second copy of which ops
it does not reach in sync with its own mapping calls. `ExprLaneTable<Lane>::seal()`
still throws `"... leaves ops unassigned"` unless every `ExprOp` is mapped,
composed, or explicitly rejected, so this is a behaviorally identical,
single-sourced replacement for the same six rejects, not a relaxation.
