---
name: kompile-chat-local-apk
description: "Build, verify, qualify, and promote the kompile-chat-local Android offline graph-chat APKs (vulkan/hexagon/tensorG3/tensorG5 flavors) from the Kompile + deeplearning4j two-reactor tree. Use when building or installing the kompile-chat-local APK, producing an Android SDX accelerator AAR, running build-tensor-g3-offline-apk.sh or build-offline-accelerators.sh, resolving Maven vs direct-helper entry points, diagnosing APK verification failures, or promoting a candidate APK to stable with a device receipt."
---

# kompile-chat-local-apk

Build, verify, qualify, and promote the kompile-chat-local Android offline graph-chat APKs (vulkan/hexagon/tensorG3/tensorG5 flavors) from the Kompile + deeplearning4j two-reactor tree. Use when building or installing the kompile-chat-local APK, producing an Android SDX accelerator AAR, running build-tensor-g3-offline-apk.sh or build-offline-accelerators.sh, resolving Maven vs direct-helper entry points, diagnosing APK verification failures, or promoting a candidate APK to stable with a device receipt.

# Kompile Chat Local — APK Builds

Build the ARM64-only, offline-first Android chat APKs. This skill spans **two reactors**:
Kompile is the consumer/packager (Gradle APK boundary), deeplearning4j is the producer
(SDX accelerator AARs and the ABI-v2 GGUF ingestion SDK).

## Mandatory preflight

1. **Load `/libnd4j-math-kernels` first** whenever this task touches native ops, kernels,
   AAR native contracts, backend capability/lowering, or device/memory behavior in the
   producer reactor. This includes downstream integration work that changes those contracts.
2. Read `kompile-chat-local/mobile/android/README.md` — it is authoritative for the build.
3. Confirm the sibling layout: `kompile-chat-local` lives at
   `<kompile-root>/kompile-chat-local`; the deeplearning4j checkout must be a **sibling**
   (`<kompile-root>/../deeplearning4j`). The Tensor G3 wrapper discovers it there.

## Flavor matrix

| Flavor | Prepared route | Device | CPU fallback |
| --- | --- | --- | --- |
| `vulkan` | SDX Vulkan lowering/capture/replay | any Vulkan GPU | forbidden |
| `hexagon` | SDX AOT replay on Hexagon/HTP | Qualcomm SoC | forbidden |
| `tensorG3` | libnd4j NNAPI pinned to one `DEVICE_ACCELERATOR` | Pixel 8a | forbidden |
| `tensorG5` | Google LiteRT-LM dispatch | Tensor G5 hardware | forbidden |

Every flavor additionally packages the provider-independent `SDX_GGUF_AOT` CPU route for
app-owned `.gguf`/`.ggml` imports; format never changes the selected `.sdz` accelerator.
All variants are arm64-v8a only. Debug-signed research APKs — production distribution needs
its own signing config.

## Entry-point decision tree

Pick ONE route per build. Never mix routes for the same artifact generation.

1. **Tensor G3 source build** → `android/build-tensor-g3-offline-apk.sh [--resume-publish]`.
   This is the ONLY supported Tensor G3 source-build entry point: it owns tool discovery,
   work root (`mobile/android/build/sdx-android-build`), resource limits (`BUILD_JOBS=2`),
   cache retention, version allocation, verification, and publication. It has no
   root-selection/quick-build/build-identity switches by design — do not add env overrides.

   **Run it as ONE command.** The managed process runner gives separate commands separate
   `/tmp` namespaces: a producer started independently may be invisible to a later packaging
   process. Do not split producers and packaging into separate invocations.

2. **Maven-owned lifecycle (any flavor)** → from the Kompile repo root:

   ```bash
   ./mvnw -o \
     -Dkompile.mobile=<vulkan|hexagon|tensor-g3|tensor-g5|all> \
     -Dmobile.android.sdk=/path/to/android-sdk \
     -Dmobile.android.ndk=/path/to/android-sdk/ndk/28.1.13356709 \
     -Dmobile.java.home=/path/to/jdk-17 \
     -Dmobile.graalvm.home=/path/to/graalvm-21.0.10 \
     -DskipTests -pl :kompile-chat-local-mobile -am install
   ```

   Maven owns lifecycle, graph-AOT production (`kompile-graph-reasoning-local`
   `android-arm64` ZIP classifier), dependency staging, and variant selection via
   `kompile-chat-local/mobile/pom.xml`. The Android child module is opt-in through
   `-Dkompile.mobile` only.

3. **Direct packaging (CI/diagnosis)** →
   `android/tools/build-offline-accelerators.sh`. Two deliberately separate modes:
   source-build (`--vulkan-aar`, `--hexagon-aar`, `--tensor-g3-aar`, `--tensor-g5-aar`)
   or release-consumer (`--sdx-release-version` + `--sdx-release-manifest` +
   `--sdx-release-artifact-root`; never mixes with source-build `--*-aar` overrides).
   Use `--work-root` for focused repair builds (disjoint `apk-stage`, `apk-jni`,
   `apk-output`; mutually exclusive with `--jni-output`/`--output`).
   `--cleanup-only` runs targeted cleanup without assembling; `--retain-staging` keeps
   intermediates for diagnosis.

## Environment requirements

- JDK 17 for AGP/Gradle (Temurin/Corretto; **never GraalVM for AGP**); every JDK resolution
  path requires complete `java`+`javac` with `java.specification.version=17`.
- Oracle GraalVM 21.0.10 / Native Image 23.1.10 for the graph-AOT producer only
  (`mobile.graalvm.home`).
- Android SDK API 35, NDK r28b (`28.1.13356709`).
- SDK discovery order: `ANDROID_HOME`/`ANDROID_SDK_ROOT` → `~/Android/Sdk` →
  `~/dev-apps/android-sdk`; pass `--android-sdk` only when nonstandard.
- Populated Gradle + Maven caches; selected provider AAR installed to local Maven before
  Maven-mode builds.

## Output locations

| Route | APK output |
| --- | --- |
| Maven mode | `kompile-chat-local/mobile/target/offline-dist/kompile-offline-graph-chat-<flavor>.apk` (+ `.sha256`) |
| Direct helper default | `mobile/android/build/offline-dist/` |
| Direct helper `--work-root` | `<work-root>/apk-output/` |
| Tensor G3 wrapper | `mobile/android/build/offline-dist/` |

APK names: `...-vulkan.apk`, `...-hexagon.apk`, `...-tensor-g3-pixel-8a.apk`, `...-tensor-g5.apk`.

## Verification gates (fail-closed)

The packager audits before AND after assembly: provider AAR validity, ELF ABI, accelerator
declaration, forbidden dependency sets; arm64-v8a only; APK signature; INTERNET present but
cleartext disabled; fixture checksum vs `offline-assets.json`; stock-Graal graph AOT +
JavaCPP wrapper present; ABI v2 exports on `libsdx_llm.so`; every AArch64 `DT_NEEDED`
bundled or explicitly allowed; provider runtime libs byte-compared to the selected AAR;
DEX loader-class allowlist (remote/legacy transports rejected). Machine contract:
`accelerators.json`. Every APK log echoes the fully resolved layout and tool/artifact
sources — grep it first when diagnosing.

## Promotion flow

Stable promotion is receipt-gated. Sequence under
`kompile-chat-local/mobile/android/tools/`:

```bash
allocate-apk-version-code.sh [--scan-root DIR] [--state-root DIR]
# build candidate ...
qualify-tensor-g3-candidate.sh --candidate-manifest FILE --model QWEN.gguf [--adb FILE] [--device-receipt FILE]
prune-offline-apk-candidates.sh --output <dir> --base <name> --keep-manifest <file> [--dry-run]
promote-offline-apk.sh --candidate-manifest FILE --device-receipt FILE
```

Promotion REQUIRES both a candidate manifest and a device receipt; it validates every
checksum sidecar, provenance hash, and host-verification field before advancing the stable
alias. Never promote by copying files manually.

## Hard rules

- Never copy generated AARs into the app source tree (`app/libs`); scripts pass resolved
  source paths to Gradle and the verifier directly.
- Cleanup is targeted exact-path removal only; never invoke Maven/Gradle/CMake `clean`
  lifecycle here. Pre-existing caller-owned AARs, final APKs+checksums, Gradle caches, and
  local-Maven artifacts are preserved by design.
- An interrupted provider rebuild invalidates its `.build-receipt`; do not hand-craft or
  restore receipts.
- Work-root mode rejects overlap between Gradle build root, JNI source root, RAM staging,
  and final output; an output path inside disposable staging is rejected.
- No Python and no host-Java tools in the supported build/audit/APK/runtime path.
- Kill builds by exact PID; many parallel sessions may share the box.

## Failure playbook

1. Read the echoed resolved layout in the APK log (exact handoff recorded per build).
2. Missing/stale producer artifacts → check `.build-receipt` presence and SHA match;
   interrupted rebuilds remove authorization before compiling.
3. Provider quarantine leftovers are removed on every producer exit; if a stale Maven
   quarantine persists, use the wrapper's cleanup preflight, not manual deletion.
4. Verification failure → identify which of the 13 audit gates tripped; the gate list above
   maps 1:1 to verifier output labels.
5. Subprocess `/tmp` visibility issues → rerun as the single wrapper command, not split steps.

## References

- [entry-points.md](references/entry-points.md) — full flag surfaces and mode rules.
- [flavors-and-producers.md](references/flavors-and-producers.md) — DL4J-side AAR production commands.
- [promotion.md](references/promotion.md) — candidate/device/promotion contract details.