# ADR 0175: Persistent JIT artifact cache for NVRTC and PTX

## Status

Accepted (2026-11-13, working tree, not committed). Built in CUDA build 56. All four
`NvrtcArtifactDiskCacheTest` phases pass against one fresh root, each 1 run, 0 failures, 0 skipped:

1. `cold` stored one entry, `cuda_0_sm_89/artifacts/nvrtc/<sha256>.jitc`.
2. `warm` was hits only, with no miss and no rewrite.
3. `corrupt` rejected the flipped CUBIN with `reason=artifact_digest`, then recompiled and rewrote it.
4. `warm` again hit the healed entry.

Amended 2026-11-24 by ADR-0191 phase 2. The tier is now an engine of the shared `KernelArtifactStore`.
Its identity function is unchanged. Its entry format and location changed, which costs one cold NVRTC
compile per kernel: `<root>/jit/<engine>/jit_<sha256>.<cubin|ptx>` + `.meta` + `.src`, with no device
directory. The v1 `<root>/<device>/artifacts/<engine>/<sha256>.jitc` files are never read; the inventory
reports them as `dsp_replay` entries that are stale with reason `retired-jit-format`. Decision items 1–3 below
describe the current form.

## Context

Every other compiled backend keeps its compiled artifacts on disk:

- Triton: `TritonCacheBundle` under `ND4J_TRITON_CACHE_DIR`.
- Vulkan: the SPIR-V and pipeline caches of ADR 0115.
- NNAPI: compilation caches under `ReplayCacheManager::getOrCreateBackendCacheDir`.
- DSP plans: ADR 0093.

The NVRTC lane had only the in-process `JitKernelCache` (`JitSegmentCacheKey`: slot range, shape
key, device profile key, device id, segment instance). So every JVM recompiled every NVRTC
segment from CUDA C to CUBIN through `nvrtcCompileProgram`. Each process paid the full compile
cost again, a long-lived service paid it on every restart, and NVRTC was the only lane whose
cold start never improved. `PtxLibmModule` had the same gap: it compiles one NVRTC wrapper per
(sm, libm symbol) for the PTX lane and kept those compiles in a process-local map.

The PTX lane's own kernels are PTX text loaded with `cuModuleLoadDataEx`. The CUDA driver's
compute cache already persists their PTX-to-SASS translation; the lane sets no `CU_JIT_CACHE_MODE`
and the build sets no `CUDA_CACHE_DISABLE`. Generating the PTX text itself is not a compile.

## Decision

1. `graph/gpu/JitArtifactDiskCache` is the CUDA JIT compilers' engine of the shared
   `KernelArtifactStore` (ADR-0191). It supplies the identity and its own load checks; its layout is
   `jitArtifactLayout(engine, compilerVersion)` in `graph/KernelArtifactLayouts.h`.
   - A `JitArtifactRequest` names:
     - the engine namespace (a `jitArtifactEngines()` row: `nvrtc` → `.cubin`, `nvrtc-ptx-libm` → `.ptx`);
     - the compiler version (`nvrtc-<major>.<minor>` from `nvrtcVersion`);
     - the target arch (`sm_XY`);
     - every compile option, in order;
     - the full generated source.
   - The identity is the SHA-256 (`sd::sha256Hex`) of a length-prefixed serialization of a magic
     word, the identity format word (`nd4j-jit-artifact-cache-v1`, fixed so a request keeps its key), and
     every one of those fields. Nothing device-specific is in it, and nothing selects a directory by device.
2. Entries live in `<ND4J_REPLAY_CACHE_DIR or ~/.ndarray/replay_cache>/jit/<engine>/`, so one entry serves
   every device and host of its arch. `ND4J_REPLAY_CACHE_ENABLED=false` disables the store along with the
   rest of the replay cache.
3. An entry is `jit_<identity>.<payload>` (the raw artifact), a `.meta` recording `cacheAbi`
   (`nd4j-jit-artifact-cache-v2`), `loweringAbi` (the compiler version), `engine`, `compilerVersion`,
   `targetArch` and `artifactSha256`, and a `.src` holding the identity serialization. The `.src` is written
   first and the store publishes the `.meta` last. A load serves the artifact only when all of these hold:
   - the store's gates pass: the `.meta` exists and records this layout's cache ABI and compiler version;
   - the `.src` matches the request byte for byte, so a hash collision or a foreign file is never served;
   - the payload's SHA-256 equals `artifactSha256`.

   Any other entry is rejected with a `JIT_ARTIFACT_CACHE reject ... reason=` DSP_DIAG(JIT) event.
   The compiler then runs and the entry is rewritten. A truncated or bit-flipped CUBIN is never
   handed to the driver.
4. Stores go through `KernelArtifactStore::atomicWrite` (a per-process, per-thread temporary file renamed
   into place), so concurrent JVMs and threads never expose a partial file. A failed store is a DSP_DIAG event, not an error:
   the compiled artifact is still used.
5. Wired call sites:
   - `NvrtcGraphBackend` segment compiles, namespace `nvrtc`, artifact = CUBIN. Module load,
     runtime binding and the in-process `JitKernelCache` are unchanged; the disk tier only
     replaces the `nvrtcCompileProgram` call.
   - `PtxLibmModule` libm wrappers, namespace `nvrtc-ptx-libm`, artifact = raw NVRTC PTX. The
     header strip and ISA floor check still run on every load.
   - The `NvrtcGraphBackend::isAvailable` probe stays uncached on purpose: it checks that NVRTC
     itself works on the device.
6. `platform-tests/pom.xml` maps `-Dnd4j.dsp.replayCacheDir` / `-Dnd4j.dsp.replayCacheEnabled` to
   `ND4J_REPLAY_CACHE_DIR` / `ND4J_REPLAY_CACHE_ENABLED`. Empty means the native defaults.

## Consequences

- A warm NVRTC run does no NVRTC compiles. Its cost is one file read and one SHA-256 per segment.
- Correctness never depends on the disk tier. Any change to the generated source, options,
  compiler or arch changes the identity. A stale, partial or corrupted entry is rejected and
  recompiled, never served.
- The generated CUDA source must be deterministic across processes, with no pointer values or
  process counters in kernel text. Otherwise every process misses. The warm phase of
  `NvrtcArtifactDiskCacheTest` fails on any miss, so such a regression is caught.
- The store has no size bound. Its growth follows the number of distinct segment sources, like the
  NNAPI and Vulkan caches. The disk-cache inventory reports it as the `jit_nvrtc` and
  `jit_nvrtc-ptx-libm` tiers and purges it by tier, by key or as stale entries.

## Verification

`NvrtcArtifactDiskCacheTest` (platform-tests) runs one phase per JVM against a fixed
`-Dnd4j.dsp.replayCacheDir`:

1. `cold`: entries are stored and output matches eager.
2. `warm`: hits only, no entry created or rewritten, output matches eager.
3. `corrupt`: the last CUBIN byte of every entry is flipped. Each entry is rejected by digest,
   recompiled and rewritten, and output matches eager.
4. `warm` again: the healed entries hit.
