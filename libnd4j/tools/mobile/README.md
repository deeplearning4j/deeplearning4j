# Mobile accelerator builds

This directory owns reproducible Android ARM64 accelerator builds for the offline chat stack. Profiles are declarative. The wrappers discover Android NDK r28, JDK 17, Maven, bounded parallelism, and a shared `/tmp/sdx-android-build` root; `SDX_*` environment variables and command-line options remain available as explicit overrides. Licensed vendor paths remain caller inputs.

Core rules:

- The application and public SDK accept one canonical SameDiff model format: `.sdz`.
- Hardware objects such as SPIR-V, Hexagon kernels, Metal libraries, and LiteRT-LM packages are compiler/cache internals, never formats selected by the app.
- Accelerator profiles disable BLAS and reject implicit slot-by-slot or application-level host fallback. Tensor G3 alone uses an explicit mixed-backend policy: EdgeTPU through NNAPI first, ACL/NEON for supported CPU segments, then bounded functional replay.
- Vulkan, Qualcomm, and Tensor G3 lowering/replay stay in SDX/libnd4j. Tensor G5 uses Google's direct LiteRT-LM NPU ABI.
- JavaCPP is transport only. Execution, tokenizer/KV state, sampling, streaming, compilation, and cache ownership remain in SDX or the selected native provider.
- Offline mode requires all source, Maven, Cargo, npm/Bazel, LFS, SDK, and vendor inputs to be pre-cached.
- AAR verifiers check AArch64 ELF closure, provider symbols, JavaCPP APIs, the common SDZ cache API, AOT policy, and forbidden host/BLAS dependencies.

## One SDZ and the compile cache

`nd4j-sdx-model` owns logical SDZ identity, target/compiler/config cache keys, immutable object publication, embedded cache extraction, and single-SDZ packaging. The logical source digest ignores `META-INF/sdx-cache/`, so an original SDZ and an enriched SDZ keep the same identity.

`tools/sdx-compile.sh` is a thin launcher over that Java API. A target compiler is invoked only on a cache miss. It receives `--input`, `--target`, and `--output` directly, without a shell. Existing prepared artifacts can be imported during migration:

    tools/sdx-compile.sh compile \
      --source model.sdz \
      --target android-arm64-vulkan \
      --cache .sdx-cache \
      --compiler-id libnd4j-vulkan-aot \
      --compiler-version 1 \
      --prepared-artifact compiled-spirv \
      --tokenizer tokenizer.json \
      --llm-config generation.json

    tools/sdx-compile.sh compile \
      --source model.sdz \
      --target android-arm64-hexagon-htp \
      --cache .sdx-cache \
      --compiler-id qualcomm-hexagon-aot \
      --compiler-version 1 \
      --prepared-artifact compiled-kernels \
      --tokenizer tokenizer.json \
      --llm-config generation.json

    tools/sdx-compile.sh compile \
      --source model.sdz \
      --target android-arm64-google-tensor-g5 \
      --cache .sdx-cache \
      --compiler-id google-litertlm-aot \
      --compiler-version 0.14.0 \
      --prepared-artifact vendor-model-package \
      --quantization-config tools/mobile/profiles/int8-per-channel-example.json

    tools/sdx-compile.sh package \
      --source model.sdz \
      --cache .sdx-cache \
      --targets android-arm64-vulkan,android-arm64-hexagon-htp,android-arm64-google-tensor-g5 \
      --output model-mobile-aot.sdz

For an integrated compiler, replace `--prepared-artifact` with `--compiler-command`, `--compiler-fingerprint`, and any repeated `--compiler-arg`. Compiler identity, version, command material, auxiliary-file digests, and `--cache-key-option key=value` values all participate in the cache key.

Mobile resolution is extraction-only and fail-closed. It never runs a compiler or silently selects a CPU path. A missing target object means the SDZ is not valid for that APK flavor.

## Android Vulkan GPU

Build the BLAS-free device-only Vulkan SDX AAR with the NDK:

    tools/mobile/build-android-accelerator.sh vulkan

The AAR links Android's system Vulkan loader and packages libnd4jvulkan, libjnisdx, functional replay, and the Java/JavaCPP runtime. Production sessions require cached AOT SPIR-V, capture the lowered command sequence once, and replay it for later tokens. Unsupported or unrecordable operations fail closed.

### Scoped Vulkan sampler bundle generation

`nd4j-sdx-model` has a sampler **recorder entry**, not a second shader compiler.
`SdxVulkanSamplerCompiler` decorates the existing `TargetCompiler` and appends
sampler assets to its graph artifact directory. `compile --sampler-config FILE`
works with both `--compiler-command` and `--prepared-artifact`; the input artifact
is copied, never changed. Configuration content, native build and enabled Vulkan
target capabilities participate in the immutable provider cache key. Offline
generation explicitly sets `GraphCompilationPolicy.artifactOutputDirectory`;
ordinary runtime plans leave it empty, even when they permit JIT, so their
bundle directory remains read-only. `VulkanPipelineCache::acquire` must
publish selected/compiler-produced bytecode through `storeToDirectory` when the
explicit offline output field is set; a global-cache-only pipeline is not a
qualified generated bundle. Prepared graph assets must already use native ABI v4;
never relabel v3 metadata. The native recorder selects ordinary/physical addressing; `nd4j.buffer_device_address` is in
the module text/key and the v4 logical operand bindings remain native-writer-owned.

The properties file enumerates **only deployed configurations** (no universal
shape/dtype coverage). For example:

```properties
count=2
sampler.0.dtype=FLOAT
sampler.0.vocab=300
sampler.0.strategy=1
sampler.0.session=true
sampler.0.stages=false
sampler.0.physicalAddresses=false
sampler.1.dtype=FLOAT
sampler.1.vocab=300
sampler.1.historyLength=65
sampler.1.strategy=2
sampler.1.temperature=0.75
sampler.1.topK=5
sampler.1.topP=0.95
sampler.1.minP=0.02
sampler.1.repPenalty=1.1
sampler.1.freqPenalty=0.1
sampler.1.presPenalty=0.1
sampler.1.typicalP=0.95
sampler.1.xtcProbability=0.5
sampler.1.xtcThreshold=0.1
sampler.1.seed=123
sampler.1.minNewTokens=2
sampler.1.stopIds=0,299
sampler.1.session=true
sampler.1.stages=true
sampler.1.mask=true
sampler.1.physicalAddresses=false
```

Contracts are scalar C-order `[1,V]` logits, INT64 `[1,historyLength]` history,
optional contiguous packed INT32 `[ceil(V/32)]` allow-mask, and explicit
GREEDY/SAMPLE strategies. The decode session binds ONE fixed-capacity prompt
buffer (`kernelspec::kDecodeSamplerHistoryCapacity` = 2^20 ids, allocated only when
penalties are enabled) and passes the live length in the runtime
`historyLength` parameter word, so one generated session module serves every
prompt length up to that capacity, including reseeds after speculative steps;
a longer history fails with an explicit error. `historyLength` in the
properties therefore only selects whether the session/penalty stages are
exercised (0 = no history); the eager `stages` variants still bake their history
shape. Add entries for each dtype/stage presence actually needed, and both
address modes if deployed. Other layouts,
batched/windowed decode and all-stop terminal policies are not claimed by this
qualification probe. Numeric knobs are runtime words, not compile variants.
Suppression-on/off eager variants are emitted when the configured stop floor can
reach both states; the session keeps one fixed stop-param capacity.

The orchestrator must first run its serialized canonical native/API + Vulkan
preset/bindings **installs** (these exports require regeneration, never a hand edit
of `Nd4jVulkan.java`). The additional model-source install, from the repo root, is:

```bash
set -o pipefail
/home/agibsonccc/dev-apps/mvn/bin/mvn -Psdx -pl :nd4j-sdx-model install -DskipTests \
  2>&1 | tee sampler-model-install.log
```

Then run from `platform-tests/` on a compatible Vulkan generation device:

```bash
/home/agibsonccc/dev-apps/mvn/bin/mvn -Ptest-vulkan exec:java \
  -Dexec.classpathScope=test -Dexec.mainClass=org.nd4j.dsp.model.SdxCompilerCli \
  -Dexec.args="vulkan-sampler-generate --sampler-config /absolute/sampler.properties --artifact-dir /absolute/sampler-spirv"
/home/agibsonccc/dev-apps/mvn/bin/mvn -Ptest-vulkan exec:java \
  -Dexec.classpathScope=test -Dexec.mainClass=org.nd4j.dsp.model.SdxCompilerCli \
  -Dexec.args="vulkan-sampler-qualify --sampler-config /absolute/sampler.properties --artifact-dir /absolute/sampler-spirv"
/home/agibsonccc/dev-apps/mvn/bin/mvn -Ptest-vulkan \
  -Dtest=SdxVulkanSamplerBundleTest test
/home/agibsonccc/dev-apps/mvn/bin/mvn -Ptest-vulkan -Dvulkan.test.groups= \
  -Dtest=SdxModelCompilerTest,SdxMultiTargetBundleTest test
```

These entry points generate/qualify **sampler-only** assets; they do not prove the
upstream graph compiler's coverage. For the complete immutable model object, use
`SdxCompilerCli compile` with the existing upstream compiler options plus
`--sampler-config /absolute/sampler.properties`. `tools/sdx-compile.sh` also accepts
an explicit `SDX_COMPILER_CLASSPATH` containing the installed Vulkan runtime;
without that classpath it remains the dependency-free packaging/cache launcher.

Qualification invalidates in-memory pipelines at the generation boundary, forbids
JIT using the explicit bundle directory, requires real pipeline creation, verifies
exact independent singleton-candidate outputs (including a greater masked logit),
and reports **zero MLIR/SPIR-V compiler calls**. VkPipeline creation is expected,
not counted as a shader compiler call. Missing/corrupt artifacts and unconfigured
shape or addressing mode fail closed even if the process cache was previously
warm. It neither reads nor populates a global shader cache during strict execution.
`autoregressive_decode` passes its actual plan compilation policy into the sampler
factory, so production session recording follows the same no-JIT gate.

Host generation only proves its enabled Vulkan target/capability band. A weaker
phone cannot load richer-target shaders; use a compatible generation baseline and
obtain a genuine cold precompiled-only **target-device receipt** (model/config and
artifact hashes, native build/device identity, exact outputs and compiler count)
before mobile qualification or promotion. Unrun device qualification is not an
unsupported-backend verdict. No Android APK/AAR/dist build is implied here.

## Google Tensor G3 NNAPI

Build and publish the canonical Pixel Tensor G3 provider from the checkout:

    tools/mobile/build-android-accelerator.sh

The default command builds and installs the tokenizer preset, generated tokenizer bindings, SDX preset, model compiler/cache API, native runtime, and JavaCPP bridge in dependency order. The promoted AAR includes `binding.json`, `provider.json`, the complete Java class contract, and the exact AArch64 native dependency closure. Its verifier cross-checks the provider ID, artifact format, target SoC, runtime library, execution policy, Java APIs, and ELF dependencies before writing the SHA-256 sidecar.

`--skip-native` is only for an incremental provider rebuild. It requires the native AAR bytes, variant, canonical path, and SHA-256 to match the atomic `.build-receipt` produced by a completed non-skipped build. A missing or stale receipt fails closed; rerun without `--skip-native` instead of selecting an intermediate AAR manually.

Tensor G3 segment placement is explicit and observable: EdgeTPU-capable NNAPI segments have first precedence, ACL/NEON handles supported CPU segments, and functional replay is the bounded final degradation path. There is no implicit whole-graph slot-by-slot fallback.

## Qualcomm Hexagon/HTP

Build the runtime contract:

    tools/mobile/build-android-accelerator.sh hexagon

For a device-ready artifact, inject the licensed adapter:

    HEXAGON_ADAPTER_LIBRARY=/path/to/libhexagon_mlir_runtime.so \
      tools/mobile/build-android-accelerator.sh hexagon --device-ready

Functional/emulated replay produces the vendor compile request from the plan's segment summary (`getPlanSegmentsSummaryJson`). On a host, each segment's `exportTargets` reports the Hexagon lane's central admission of that range on every canonical `hexagon:v<arch>` profile; `--device` selects the one the kernels are compiled for. Finalized kernels (cache ABI `sdx-hexagon-aot-v3`) record inclusive segment bounds, exact shape keys, cache/adapter ABI, SoC, the admission identity (engine, device profile key, one KernelSpec row per slot, and the members' lowering contract -- a SHA-256 of what those rows lower to, so a kernel baked by an earlier lowering never matches), byte size, and SHA-256. A lowering change therefore needs no cache-ABI bump; re-export the kernels. The device recomputes that identity from its own admission and refuses any artifact whose record differs:

    tools/mobile/hexagon-aot.py plan \
      --segments-json replay-segments.json --soc SM8650 --device hexagon:v73 \
      --model-id local-chat --output hexagon-request.json

    # Run the licensed vendor compiler for every request segment.

    tools/mobile/hexagon-aot.py finalize \
      --request hexagon-request.json --kernel-dir compiled-kernels

The resulting directory is supplied to the SDX compiler SPI or the temporary `--prepared-artifact` adapter above.

## Google Tensor G5 TPU

The Tensor G5 provider is built from pinned LiteRT-LM 0.14.0 and Google's direct Tensor dispatch library. It fixes the backend to `npu`, validates `Build.SOC_MODEL`, and exposes no CPU/GPU/NNAPI selector:

    tools/mobile/build-google-tensor-g5.sh

The script builds the direct-NPU runtime and JavaCPP bridge, packages the exact AArch64 dependency closure, embeds the common SDZ cache API, and runs `verify-google-tensor-g5-aar.sh`. It does not download or bundle a gated model.

The provider's native boundary still consumes a vendor object, but Android receives only the enriched SDZ. SDX validates and extracts the Tensor target into an app-owned immutable cache before constructing the LiteRT-LM session.

## INT8 contract

`validate-int8-quantization.py` currently validates the fail-closed research metadata used by the Tensor compiler. It requires symmetric INT8 per-channel weights with FLOAT32 scales, vendor AOT execution, and disabled float fallback. Fully INT8 activations additionally require representative calibration metadata and a dataset digest.

    tools/mobile/validate-int8-quantization.py \
      tools/mobile/profiles/int8-per-channel-example.json

Pass the validated file to `sdx-compile.sh compile --quantization-config ...`; its digest becomes part of the compile key and the metadata is stored inside the immutable target object. Moving this validator into the backend-neutral Java compiler API is the remaining Python cleanup item.

## Outputs

The default build root is `/tmp/sdx-android-build/accelerator/<variant>` (or `$SDX_ANDROID_BUILD_ROOT/accelerator/<variant>`). Its `dist` directory contains the complete JavaCPP AAR and SHA-256 sidecar:

- `sdx-runtime-android-arm64-vulkan.aar`
- `sdx-runtime-android-arm64-hexagon.aar`
- `sdx-runtime-android-arm64-tensor-g3.aar`
- `sdx-chat-runtime-android-arm64-google-tensor-g5.aar`

Models remain separate `.sdz` inputs; licensed vendor adapters remain external inputs.
