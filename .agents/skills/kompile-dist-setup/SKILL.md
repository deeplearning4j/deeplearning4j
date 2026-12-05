---
name: kompile-dist-setup
display_name: Kompile Distribution Setup
description: "Set up, build, and install the kompile local distribution: how to avoid building DL4J from source (prebuilt repo / local ~/.m2 SNAPSHOTs / reuse options), native image builds vs --jars-only JAR tier, the build-dist.sh variants, and install.sh landing under ~/.kompile. Use when producing or repairing a local kompile dist, choosing native vs jars-only, wiring DL4J artifacts without rebuilding them, or installing/upgrading to /home/$USER/.kompile."
---

# Kompile Distribution Setup

Set up, build, and install the kompile local distribution: how to avoid building DL4J from source (prebuilt repo / local ~/.m2 SNAPSHOTs / reuse options), native image builds vs --jars-only JAR tier, the build-dist.sh variants, and install.sh landing under ~/.kompile. Use when producing or repairing a local kompile dist, choosing native vs jars-only, wiring DL4J artifacts without rebuilding them, or installing/upgrading to /home/$USER/.kompile.

# Kompile Local Distribution Setup

Work the kompile distribution task: $ARGUMENTS

Follow the steps below in order. Do not skip the environment checks.

## 0. Ground rules (from AGENTS.md — read first)

- Plan before changing anything; do not overengineer. **No git resets** — never switch/reset the caller's checkout.
- `mvn` is at `/home/agibsonccc/dev-apps/mvn/bin/mvn` (never claim it is missing; scripts auto-fall back to it).
- DL4J must not be rebuilt reflexively. Kompile consumes DL4J via `-Dnd4j.version` (default `1.0.0-SNAPSHOT`) + `-Dnd4j.backend` / `-Dkompile.backend` — the artifacts are expected to ALREADY exist in `~/.m2/repository/org/eclipse/deeplearning4j/` (they come from the local deeplearning4j checkout, built separately). The only authority for DL4J state is the local DL4J source checkout; never refresh remote snapshot metadata.
- Serialize native builds and GPU tests; never run two native-image builds concurrently on this host.

## 1. Decide the execution form: native images vs `--jars-only`

Canonical orchestrator: `build-dist.sh <variant> [options]` at the repo root.

**Native image build** (`default`; what `-Dkompile.dist=true` does):
- AOT GraalVM compilation to a single executable in `bin/` (`kompile`, `kompile-model`, `kompile-agent`, `kompile-app-cli`, `kompile-component`, `kompile-server`, `kompile-chat`, `kompile-crawl-manager`, `kompile-model-staging`, `kompile-model-serving`, `kompile-pipeline-serving`).
- Requires JDK **21-graal** (`GRAALVM_HOME`, default `~/.sdkman/candidates/java/21.0.10-graal`); JDK 17 hits an unfixable huge-object layout limit.
- Each component is built with `mvn package -Dkompile.dist -DskipTests ...` (throttled by `--parallel N`, default 1; serial unless you have RAM to spare).
- Pros: instant start, no JVM needed, subprocesses re-exec the same binary (`ManagedSubprocessLauncher` re-execs the running native binary for `--subprocess=<type>`). Cons: hours of build time, needs huge RAM (64 GiB recommended for server images).
- Side-loaded JNI libraries are staged into `lib/` by `stage-native-libs.sh`; every binary gets normalized by `normalize-elf-portability.sh`.

**JAR-tier build** (`--jars-only` — implies `--skip-native`):
- Skips ALL native images. Produces shaded/exec JARs into `lib/` instead: `kompile-cli.jar` (shaded CLI), `kompile-server.jar` (Spring Boot exec jar from `-Dkompile.uber`), `kompile-chat.jar`, `kompile-crawl-manager.jar`, `kompile-model-staging.jar`, `kompile-model-serving.jar`, `kompile-pipeline-serving.jar`, `kompile-scripting-worker.jar`, plus `jbang-catalog.json` and the JBang wrapper `bin/kompile` (a bash script) + `bin/kompile.sh`.
- Needs only the bundled jlink `runtime/` (auto-built via `jlink` from a `jmods/`-bearing JDK) or any system Java 17+.
- This is the **canonical release lane**: GitHub `release.yml` publishes `kompile-dist-<V>-full-linux-x86_64.tar.gz` exactly this way (`./build-dist.sh full --jars-only --skip-maven-install`). Release assets also ship stable jar names (`kompile-cli.jar`, `kompile-server.jar`, …).
- Launcher preference order at runtime: `bin/` native binary → `lib/*.jar` via launcher script → dev tree. A healthy dist ships BOTH forms per server component ("dual-form contract"); `--jars-only` deliberately relaxes only the native half. Manifest `.dist-info.json` records per-component `{"native": bool, "jar": bool}`.
- `--skip-java-build` reuses existing `target/` (fast repackage; a backend-mismatch guard invalidates stale exec JARs against the selected `ND4J_BACKEND`); `--skip-native` alone keeps the JAR tier and skips only AOT.

## 2. Choose a variant

| Variant | What it packages | Backend |
|---|---|---|
| `cli-only` | CLI only (AOT binaries; no server, no runtime) | none unless `--backend-profile` given |
| `local` | CLI + `kompile-model-serving` + `kompile-pipeline-serving` natives only; no staging/web/batch server | `nd4j-native` (cpu) |
| `full` | everything: CLI + app-main + staging + personas (chat :8081, crawl-manager :8082) + bundled jlink runtime | `nd4j-native` |
| `hosted` | CLI + app-main + staging (API-key LLM users, no ND4J) | none |
| `cpu-intel` | full + AVX2-native CPU flavor | `nd4j-native` + `-Dlibnd4j.extension=avx2` |
| `cpu-arm` | full for aarch64 | `nd4j-native` |
| `cuda` | full with CUDA backend | `nd4j-cuda-12.9` (default; `--cuda-version 12.6` optional) |
| `amd-zluda` | full with ZLUDA | `nd4j-zluda-12.9` (ROCm 7.2.4 default) |

Every variant accepts `--jars-only`. Backend flags (`-Dnd4j.backend=... -Dkompile.backend=... -Djavacpp.platform=...`) must reach EVERY Maven invocation; `build-dist.sh` composes them into `MAVEN_BUILD_ARGS` automatically — pass `--backend-profile` instead of hand-rolling flags.

## 3. How to avoid building DL4J from source

Try these in order; stop at the first that works.

### Option A — prebuilt DL4J already in `~/.m2` (fastest, the default)
Kompile defaults to `nd4j.version=1.0.0-SNAPSHOT` resolved straight from the local Maven repo. If `~/.m2/repository/org/eclipse/deeplearning4j/nd4j-<backend>/1.0.0-SNAPSHOT/` exists with the classifier JAR matching the platform, just run the dist build; no DL4J build happens. Example check:
```bash
ls ~/.m2/repository/org/eclipse/deeplearning4j/nd4j-cuda/1.0.0-SNAPSHOT/ 2>/dev/null | head
ls ~/.m2/repository/org/eclipse/deeplearning4j/nd4j-native/1.0.0-SNAPSHOT/ 2>/dev/null | head
```
Watch for the >6h vintage guard in `build-dist.sh`: if `org/eclipse/deeplearning4j` SNAPSHOT jars span more than 6 hours of build timestamps, the script warns that mixed vintages cause illegal-memory-access crashes — rebuild the nd4j reactor at HEAD **in one pass** from the DL4J checkout (this is the only sanctioned DL4J rebuild).

### Option B — consume a prebuilt DL4J Maven repository (`DL4J_MAVEN_REPOSITORY_URL`)
Set `DL4J_MAVEN_REPOSITORY_URL` (and optionally `DL4J_MAVEN_REPOSITORY_ID`, default `dl4j-release`; credentials belong in `settings.xml` under that id). This appends `-Ddl4j.repository.id` / `-Ddl4j.repository.url` to every Maven call, which activates the root-pom `dl4j-repository` profile that adds the remote repository — kompile then downloads backend jars instead of resolving them from `~/.m2`. Also set `-Dnd4j.version` to the published (non-SNAPSHOT) DL4J version if the repository serves releases:
```bash
DL4J_MAVEN_REPOSITORY_URL=https://my.repo/maven2 DL4J_MAVEN_REPOSITORY_ID=dl4j-release \
  ./build-dist.sh cuda --jars-only
```
Or pass the repository explicitly for a one-off Maven run:
```bash
mvn verify -Dkompile.backend=cuda-12.9-cudnn -Dnd4j.version=<ver> -Ddl4j.repository.url=file:///path/to/repo
```

### Option C — reuse a prebuilt libnd4j C++ tree (`--skip-cpp` / `--libnd4j-home`)
When a DL4J build IS required but the expensive C++ part already exists, `build-scripts/build-dl4j-backend.sh` supports:
- `--skip-cpp` — build only `nd4j-*-preset` and `nd4j-*` Java artifacts, skip `:libnd4j` C++ compilation entirely.
- `--libnd4j-home <path>` — point at a prebuilt libnd4j C++ tree; skips the C++ build.
- DL4J's own `bootstrap-libnd4j-from-url.sh` can fetch a CI-hosted prebuilt libnd4j zip instead of compiling.
This turns a multi-hour native compile into minutes of Java packaging.

### Option D — skip DL4J entirely in the platform build
`build-scripts/build-kompile-local.sh <platform> ... --skip-dl4j --skip-java` — for `local`-variant rebuilds when the DL4J closure is unchanged.
For repository-only builds that need the SDK runtime payloads (ZIP/AAR lanes), point `DL4J_SDX_ASSETS_DIR` at an extracted DL4J sdk-assets shard (one subdirectory per platform); otherwise `build-dist.sh --sdx-assets DIR`. Without it, non-native distribution assembly fails closed with "repository-only ... builds require --dl4j-sdk-assets DIR".

### When a DL4J source build is actually unavoidable
Use `build-scripts/build-dl4j-backend.sh` (wraps `../deeplearning4j`, requires ccache):
```bash
# plain CPU
build-scripts/build-dl4j-backend.sh --chip cpu
# CUDA 12.9 + cuDNN
build-scripts/build-dl4j-backend.sh --chip cuda --cuda-version 12.9 --helper cudnn
# then consume with -Dnd4j.version=<pinned-or-snapshot> -Dkompile.backend=<profile>
```
NOTE: do NOT run `mvn clean` in the DL4J tree for iterative native work (deletes blasbuild, forces expensive Triton/LLVM recompiles).

## 4. Build the distribution

```bash
cd <kompile-repo-root>
export GRAALVM_HOME="${GRAALVM_HOME:-$HOME/.sdkman/candidates/java/21.0.10-graal}"   # needed only for native tier
export JAVA_HOME="${GRAALVM_HOME}"

# Canonical local setup (jars tier, CUDA, like the currently installed dist):
./build-dist.sh cuda --jars-only

# Or the full AOT product (hours; serialize; --parallel 1 default):
./build-dist.sh cuda

# Iterative repackage only (reuses target/):
./build-dist.sh cuda --jars-only --skip-java-build

# Hosted (no DL4J) / plain CPU variants:
./build-dist.sh hosted
./build-dist.sh cpu-intel          # needs the linux-x86_64-avx2 classifier in ~/.m2
```
Output: `dist/kompile-dist-<version>-<variant>-<classifier>.zip` (+ `.tar.gz`, + `.sha256`). The classified archive is also installed into the local Maven repo as `ai.kompile:kompile-dist:<version>:<zip|tar.gz>:<classifier>` unless `--skip-maven-install`. Log files land in `/tmp/kompile-java-build.log` and `/tmp/kompile-*-native.log`.

## 5. Install to `~/.kompile`

The install script is `install.sh` at the repo root. Two routes:
```bash
# Route 1 — from GitHub releases (recommended for published versions):
curl -fsSL https://get.kompile.ai/install.sh | bash
curl -fsSL https://get.kompile.ai/install.sh | bash -s -- --version 1.0.0 --variant cuda

# Route 2 — from a locally built archive (no upload):
KOMPILE_BASE_URL=file:///home/$USER/<repo>/dist KOMPILE_VERSION=<ver> bash install.sh --variant cuda
```
Key facts:
- Default install dir is **`~/.kompile`** (`$HOME/.kompile`); override with `--dir` / `KOMPILE_INSTALL_DIR`. If `bin/` is not on PATH it prints the export line; `--modify-path` appends it idempotently to the shell profile.
- Variant auto-selection: tries `full` first, falls back to `cli-only` when the full archive is not published for the platform. `--variant` accepts: full, local, cli-only, hosted, cpu-intel, cpu-arm, cuda, amd-zluda; `--backend-profile` selects backend-qualified lanes (cpu, cpu-avx2, cuda-12.9, zluda-rocm-7.2.4, zluda-rocm-10.0.0).
- Before extraction it **removes exactly the files listed in the previous `manifest.sha256`** (making same-version reinstalls deterministic while preserving user state like `config/`, `data/`, `models/`, `components/`, git-xet in `bin/`), cleans pre-manifest legacy names, then extracts with `--strip-components=1`.
- It verifies the `.sha256` checksum when present, marks `bin/*` and `runtime/bin/*` executable, prints the bundled Java version, and seeds the standard directory structure: `config/ data/input_documents/ uploads data/shared_files data/prompt-templates data/models/.staging data/logs data/tool-definitions data/folders data/mcp-servers data/mcp-bridges data/pids anserini/indexes components` — plus writes `.version`, and the archive itself carries `.variant` and `.dist-info.json`.
- Finishes by running `kompile doctor --no-color` (failures never abort the installer).

### Installed layout reference (`/home/$USER/.kompile`)
```
~/.kompile/
├── bin/          kompile (launcher script in jar-tier; AOT binary in native tier),
│                 kompile-server.sh, kompile-chat.sh, kompile-crawl-manager.sh,
│                 kompile-model-staging.sh, kompile-sdk-serving.sh (+ lib*.so shims in native tier)
├── lib/          kompile-cli.jar, kompile-server.jar, kompile-chat.jar, kompile-crawl-manager.jar,
│                 kompile-model-staging.jar, kompile-model-serving.jar, kompile-pipeline-serving.jar,
│                 kompile-scripting-worker.jar, kompile-sdk-serving.jar (+ side-loaded JNI libs)
├── runtime/      bundled jlink JDK (jar tier needs it or a system Java 17+)
├── conf/, config/, data/, components/, fact-sheets/, anserini/, archives/, build-scripts/
├── jbang-catalog.json, JBANG.md, manifest.sha256
└── .version, .variant, .dist-info.json
```
Verify after install: `cat ~/.kompile/.dist-info.json` (check `variant`, `backend`, per-component `native`/`jar` flags), `ls ~/.kompile/bin ~/.kompile/lib`, then `~/.kompile/bin/kompile doctor`.

## 6. Verification checklist (do not skip)

1. `~/.kompile/.dist-info.json` — correct `variant`/`backend`; server components should report both forms present when a native dist was requested, or `jar:true` for a jars-only dist.
2. Java resolution works: `~/.kompile/bin/kompile --version` (uses `$KOMPILE_JAVA` → `runtime/bin/java` → `$JAVA_HOME` → PATH order internally).
3. Endpoints after `kompile project start` (from a project dir, not the repo root): app-main `:8080/api/setup/status`, chat `:8081`, crawl-manager `:8082` (`/api/unified-crawl/jobs/active`), staging `:8090/api/staging/models`.
4. For CUDA dists, confirm the lane's backend artifact is actually inside the exec jar (`unzip -l ~/.kompile/lib/kompile-server.jar | grep nd4j-cuda`) — the backend-mismatch guard in build-dist.sh exists precisely to catch stale lanes.
5. If a subprocess starts but is missing classes, delete the adjacent `.boot-inf-extracted/` directory — subprocess classpaths are extracted there and silently go stale after swapping component jars.

## 7. Troubleshooting quick table

| Symptom | Cause → fix |
|---|---|
| `Could not find artifact ... linux-x86_64-avx2` mid-build | cpu-intel flavor but no avx2 classifier in `~/.m2`; build libnd4j+nd4j-native with `-Dlibnd4j.extension=avx2` once, or use plain `full`/`cpu-arm` |
| Vintage guard warning (`>6h span`) | mixed DL4J SNAPSHOT vintages in `~/.m2`; rebuild nd4j reactor at HEAD in ONE pass from the DL4J checkout |
| Native build OOM / huge-object limit | wrong JDK (17) or insufficient RAM; use 21-graal and a 64 GiB runner for server images; `--parallel 1` |
| Exec jar missing after `--skip-java-build` | stale/absent `-exec.jar` for this backend lane; drop `--skip-java-build` so Step 1b rebuilds it (`-Dkompile.uber` for app-main) |
| `bin/kompile` is a shell script, not binary | that is the jars-only/JBang wrapper tier — expected; native tier ships an ELF binary there instead |
| Distributed run won't start: `KOMPILE_DIST_HOME` unset | launcher scripts export it; when invoking manually set `KOMPILE_DIST_HOME=~/.kompile` so the backend resolver finds `lib/backends` |
| install.sh: full variant not published | expected on some platforms; it auto-falls back to `cli-only`, or pass `--variant` explicitly |

Deliverable: report which form (native/jars), variant, DL4J avoidance option used, the exact commands run, and the final `.dist-info.json`.