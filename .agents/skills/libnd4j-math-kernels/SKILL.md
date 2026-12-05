---
name: libnd4j-math-kernels
description: "Implement, fix, or review libnd4j math and custom-op kernels across native artifacts, optimized platform helpers, and compiled graph emitters, including CPU, CUDA/ZLUDA, Vulkan, Triton, TPU/PJRT, ARM/mobile, Apple, and vendor libraries when in scope. Covers template dispatch, promotion/accumulation, selective rendering, view-safe indexing, backend capability/lowering, replay, and platform-tests."
---

# libnd4j-math-kernels

Implement, fix, or review libnd4j math and custom-op kernels across native artifacts, optimized platform helpers, and compiled graph emitters, including CPU, CUDA/ZLUDA, Vulkan, Triton, TPU/PJRT, ARM/mobile, Apple, and vendor libraries when in scope. Covers template dispatch, promotion/accumulation, selective rendering, view-safe indexing, backend capability/lowering, replay, and platform-tests.

# libnd4j Math Kernels

Build kernels as framework components, not standalone loops. Preserve one op contract from declaration through shape inference, dtype dispatch, every in-scope artifact-native implementation, optional platform helper, compiled graph lowering/emitter, replay lifecycle, and backend-specific tests.

## Preflight

1. Read the nearest `AGENTS.md` and obey its build, test, safety, and generated-code rules.
2. Inspect the current worktree and do not overwrite unrelated changes.
3. Find the nearest semantic analog and read every layer: declaration/implementation/shape function, helper ABI, all artifact-native implementations, enabled platform helpers, graph capability/emitter/lowering paths, dtype/accumulator policy, build admission, and backend tests.
4. Write down the contract before coding:
   - input, output, and computation dtypes;
   - shape/rank/broadcast rules;
   - empty-input behavior;
   - in-place and aliasing behavior;
   - C/F order and arbitrary-view behavior;
   - whether the kernel fully writes or accumulates output;
   - per-backend numerical tolerance, accumulation, exceptional-value, cache, and replay behavior.

Do not copy one source file as a complete template. Many older helpers contain legacy synchronization, broad type lists, missing selective guards, or unsafe layout assumptions.

## Required architecture

For a declarable math op, keep the standard layers aligned:

- `libnd4j/include/ops/declarable/headers/*.h`: guarded public op declaration.
- `libnd4j/include/ops/declarable/generic/<domain>/*.cpp`: guarded validation, helper call, shape logic, exact dtype descriptor, and op-local traits.
- `libnd4j/include/ops/declarable/helpers/<name>.h`: small non-templated `SD_LIB_HIDDEN` helper ABI; only truly shared scalar math belongs inline here.
- `helpers/impl/<name>.cpp`: only when one backend-neutral implementation is correct.
- Otherwise, implement every artifact-native backend in the requested/advertised scope. CPU and CUDA use their helper/loop trees; ZLUDA validates the CUDA path separately; Vulkan uses its device emitter/lowering pipeline rather than CPU/CUDA TUs; TPU/PJRT support requires a complete non-stub runtime path. Never substitute a host or slot-by-slot fallback for a device implementation.
- `platform-tests/`: all tests.

For a new op, start with [op-authoring-and-runtime-integration.md](references/op-authoring-and-runtime-integration.md), then read [architecture-and-dispatch.md](references/architecture-and-dispatch.md) and build the required matrix from [backend-coverage.md](references/backend-coverage.md).

## Non-negotiable kernel rules

- Treat input/output storage dtype, expression compute dtype, accumulator dtype, and count/index dtype as separate contracts, then keep the descriptor, shape function, selector lists, C++ templates, and instantiations consistent with those contracts.
- For reductions and repeated arithmetic, define `AccT` or use framework `OpType::InterType`. The identity, local accumulator, CPU partials, CUDA shared/global scratch, merge/atomic operands, and post-process input must use that same type; cast only at the final output store.
- Selector arity counts independently templated C++ dtypes, not tensor count; a fixed output type can be hardcoded. Selector arguments are call expressions; `BUILD_*_TEMPLATE` arguments are function declarators. Use TWICE/THRICE selector variants for repeated same-dtype template slots; pair TWICE with `BUILD_SINGLE_TEMPLATE_TWICE`, and keep THRICE's definition visible because no matching instantiation macro currently exists. Use the narrowest valid `SD_*_TYPES` list.
- Preserve selective builds: guard the declaration, generic op, and backend translation units with the same `NOT_EXCLUDED(OP_name)` policy. Never edit generated selective-rendering headers.
- Do not infer backend support from a directory, `Engine` enum, op trait, or mapping-table entry. Require CMake admission, exact capability checks, a complete emitter/lowering/execute path, and real backend tests.
- Optional platform helpers must reject unsupported contracts before invocation. Device-only artifacts and compiled backends must never hide missing support with host tensor math, implicit slot-by-slot execution, or post-start fallback.
- Include and inspect the live math/type utilities before use: `DataTypeUtils`, `promote_type`, and `AggregateType` are distinct policies, and current BFLOAT16 pairwise output promotion does not agree with compile-time promotion. Likewise, `sd_exp` is clamped and `sd_log` epsilon-handles zero. Fix a shared mismatch at its root; never hide it with backend-local casts.
- Never use `ews()` as proof of contiguity. General paths must map logical coordinates through each operand's own shape and strides. Fast paths require explicit contiguity/order proof.
- `bufferAsT()` and `specialBuffer()` are already shifted to a view's base. Use relative stride-derived offsets; do not add `NDArray::offset()` again.
- Never pass an argument literally named `idx` to `INDEX2COORDS`; the macro declares an internal `idx` and would self-initialize. Use names such as `linearIndex`.
- If the op is inplaceable or otherwise permits aliasing, do not mark potentially aliased input/output pointers `__restrict__`. Use restrict only when validation and the public contract prohibit aliasing.
- CPU code uses existing loop/`LoopKind`/TAD/SIMD primitives plus `samediff::Threads` and `PRAGMA_THREADS_*`/`PRAGMA_REDUCE_*`. Prefer unit-increment logical iteration; do not duplicate a framework loop or write raw OpenMP pragmas.
- CUDA code reuses loop/reduction/device primitives, uses `SD_KERNEL`/`SD_DEVICE`/`SD_HOST_DEVICE`/`SD_INLINE`, the supplied stream, grid-stride loops with `LongType`, `prepareSpecialUse`/`registerSpecialUse`, and capture-aware error checking. Shared-memory reductions are typed/sized with `AccT` and barrier-safe. Never add an unconditional synchronization.
- Register named CUDA launch dimensions in `LaunchDims.h` and both maps in `LaunchDims.cu`; reject zero work before launch and validate environment-overridden dimensions against device and algorithm constraints. Do not hardcode launch sizes.
- Use `PointersManager` only for real temporary device allocations or host metadata tables. `specialShapeInfo()` is already device-resident.
- Do not edit generated bindings. If API exposure changes, update declarations/presets and regenerate through the normal build.

Read [op-authoring-and-runtime-integration.md](references/op-authoring-and-runtime-integration.md) for the full lifecycle, [types-selective-rendering-and-math.md](references/types-selective-rendering-and-math.md) for dtype design, [accumulation-and-reductions.md](references/accumulation-and-reductions.md) for `AccT`/`InterType`, [backend-coverage.md](references/backend-coverage.md) for backend coverage, [cpu-cuda-kernel-contracts.md](references/cpu-cuda-kernel-contracts.md) for mechanics, and [optimization-and-reusable-primitives.md](references/optimization-and-reusable-primitives.md) before optimizing or writing a custom loop.

## Reference implementations

Use these as focused examples, not wholesale templates:

- `generic/linalg/lgamma.cpp` + `helpers/{cpu,cuda}/lgamma.*`: helper boundary and same-mode dispatch. Do not copy the CUDA launcher's blocking synchronization.
- `helpers/{cpu,cuda}/squared_relu.*`: logical-coordinate/stride indexing and memory-use registration. Add complete selective guards and follow the current instantiation policy rather than copying omissions.
- `helpers/zeta.h`: shared `SD_HOST_DEVICE` scalar math using `math::sd_*`.
- `helpers/cpu/sequence_mask.cpp`: two independent dtype parameters.
- `helpers/cpu/crop_and_resize.cpp` and `helpers/cuda/image_resize.cu`: three independent dtype parameters.
- `helpers/Loops.h`, `LoopKind`, `ConstantTadHelper`, and `loops/{cpu,cuda}`: reusable transform/broadcast/reduction and layout-specialized primitives.
- `ops/op_macros_reduce.h` plus `loops/{cpu,cuda}/reduce/*`: framework `OpType::InterType` across identities, partials, merges, and post-processing.
- `helpers/cpu/softmax.cpp`, `helpers/cuda/activations.cu`, and `helpers/cuda/device_primitives.cuh`: custom `AccT`, warp/block reductions, and shared-memory contracts.
- `graph/gpu/TritonKernelExprLane.cpp` (`ExprLaneTable<TritonExprLane>`, sealed via `kEngineTriton`) and `TritonTargetDispatch*`: multi-target Triton admission/emitters and NVIDIA/AMD/Intel loading.
- `graph/vulkan/VulkanOpLowerings.cpp` (`ExprLaneTable<VulkanSimtLane>`, sealed via `kEngineVulkan`) and `VulkanSegmentRecorder.*`: Vulkan support shared by eager and replay. There is no `VulkanKernelEmitterCatalog`/descriptor-hash catalog in the live tree.
- `graph/tpu/TpuGraphBackend.*`, `graph/tpu/StableHloGraphLowering.cpp`/`StableHloKernelExprEmitter.cpp` (`ExprLaneTable<StableHloLane>`, sealed via `kEngineStableHlo`; `HloIRBuilder` no longer exists), and `platform/pjrt/*`: TPU surfaces; inspect explicit stubs before claiming support.
- `platform/{mkldnn,armcompute,accelerate,cudnn,miopen}`: optional eager helpers with exact `PLATFORM_CHECK` admission.

## Implementation sequence

1. Follow the end-to-end op-authoring lifecycle: declaration, matching implementation macro, validation, shape/output allocation, dtype/traits, helper ABI, device/memory contract, and public API exposure.
2. Select the exact number of template dtype parameters, narrow type lists, `ComputeT`, `AccT`/`InterType`, `OutputT`, and count/index types.
3. Implement each required artifact-native path: CPU, CUDA/ZLUDA, Vulkan emitter/lowering, TPU, or other selected primary artifacts. Keep unsupported paths honestly rejected.
4. Add optional oneDNN/ACL/Accelerate/cuDNN/MIOpen/PJRT helpers only with complete pre-invocation checks and semantic parity.
5. Add graph-backend capability plus real emit/lower/compile/audit/execute/cache support for each backend the op is meant to enter, including Triton and Vulkan catalogs where applicable.
6. Follow template-instantiation conventions and verify declarators/lists exactly.
7. Optimize by reusing loop/TAD/SIMD/reduction/launch/vendor/emitter primitives, removing sync/allocation, then adding proven fast paths and measured fusion.
8. Test all promised dtype/layout/alias/accumulator combinations and benchmark every optimized backend path.
9. Re-read every changed layer as one contract. Fix production code rather than weakening tests or routing around a backend.

## Completion gate

Read [testing-and-review.md](references/testing-and-review.md). Do not claim completion until:

- every in-scope artifact-native backend and admitted optimized/compiled path implements the same declared semantics;
- selective compilation and template instantiation are complete;
- contiguous, F-order, offset-view, stepped-view, and caller-provided output cases pass where applicable;
- mixed and low-precision cases verify output dtype, accumulator precision, partial-buffer representation, and numerical behavior;
- no duplicated framework primitive, per-element allocation/accessor, raw platform keyword/OpenMP pragma, `ews()` gate, hardcoded launch size, untyped shared accumulator, unsafe barrier, or unconditional synchronization was introduced;
- for implementation work, every exact user/project-approved in-scope artifact build and targeted backend `platform-tests` command passes. If any required backend build command was not provided, ask rather than inventing a partial build. For an explicitly read-only review, do not build or test; report validation as not run.