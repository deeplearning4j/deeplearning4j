# GitHub release worker

`build-deploy-cross-platform.yml` is the general GitHub release dispatcher. Its `workflow` input selects a logical matrix ID from `release/github/workflow-matrix.json`; those IDs retain the historical `build-deploy-*.yml` names but do not require matching physical workflow files. Dedicated compatibility and Linux ARM64 CUDA dispatchers select a fixed matrix through the same `.github/workflows/_release-worker.yml`. The shared worker obtains its classifiers from `release/aws/release-plan.json` through the matrix and executes `release/aws/build-platform.py` locally on GitHub Actions; the historical directory name does not select an AWS farm.

Linux jobs run in the container image declared for their canonical shard. Windows and macOS jobs run directly on the matching GitHub-hosted runner. Every shared-worker job rejects a non-GitHub-hosted runner before checkout or build; runner overrides must also select GitHub-hosted runners. `bootstrap-worker.sh` and `bootstrap-worker.ps1` install host prerequisites that are not supplied by those images.

## Compiler cache

The shared GitHub worker uses Cloudflare R2 for compiler, toolchain, and dependency caches. It requires `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY`; credentials are passed through environment variables, not written into generated worker configurations. The private bucket is `dl4j-cache` at `https://318204901782458555a243ad96f80e3f.r2.cloudflarestorage.com`, using the S3 API with region `auto`. Compiler objects retain prefix `deeplearning4j/releases/compiler-cache/v1`.

`run-release-worker` selects `--r2-cache` and installs S3-enabled sccache binaries. Cache object paths and snapshot identities are preserved during the transport cutover. The generated `snapshotIdentityBackend: azure` value preserves the historical snapshot naming scheme; it does not select Azure transport. The normal worker does not require `AZURE_SCCACHE_CONNECTION_STRING` or silently fall back when R2 secrets are absent.

## Existing Azure cache and Maven repository migration to R2

`migrate-cache-to-r2.yml` is a manual, GitHub-hosted transfer, not a native build.
It requires `AZURE_SCCACHE_CONNECTION_STRING`, `R2_ACCESS_KEY_ID`, and
`R2_SECRET_ACCESS_KEY`. The private destination is bucket `dl4j-cache` at
`https://318204901782458555a243ad96f80e3f.r2.cloudflarestorage.com`.

Run `preview` first to check credentials and inventory the compiler, toolchain,
and dependency cache namespaces. Then run `copy`; it preserves object paths,
copies missing/changed objects, and verifies source/destination bytes with
`rclone check --download --one-way`. `verify` repeats just the byte check.
Empty source namespaces fail rather than being reported as successful migrations.
No mode deletes Azure objects or extra R2 objects. Failed/interrupted copies can
be rerun; no cache clearing or recompilation is needed.

Copying and byte verification both read Azure data and can incur Azure egress
charges. Source writers must be quiesced for the final delta and verification;
a live copy is not an atomic snapshot. Inspect the Actions inventory and final
verification result, not just the transfer progress. Use the already-registered dispatcher on the working branch:

```bash
gh workflow run build-deploy-cross-platform.yml --ref ag_new_release_updates_2 \
  -f cacheMigration=preview
```

After reviewing the preview, use `cacheMigration=copy`. The migration option
skips all build and publication jobs; ordinary dispatches remain unchanged.
Kompile's native AOT image cache (`deeplearning4j/releases/kompile-native-cache/v1`)
is not part of `all`; add `-f cacheNamespace=kompile` to copy it.

For the existing Maven repository, add `-f cacheNamespace=maven`, first with
`cacheMigration=preview`, then `copy` and `verify`. This explicitly copies
`releases/deeplearning4j/releases/maven-repository` from the existing
`dl4jrel26302370c1eeb25` Azure account to
`dl4j-cache/deeplearning4j/releases/maven-repository` in R2. It retains every
relative path, including snapshot metadata, classifiers, checksums and hidden
completion markers; no include/exclude filter is applied. `all` remains limited
to the three worker caches. Sonatype snapshot and Central publishing remain
unchanged; an R2 data copy does not repair missing Sonatype snapshot metadata.

`DL4JResources` uses the separate `dl4jdata` Azure account, with datasets,
models and resources containers. The release/cache account credential is not
access to that account. Resource migration requires verified source listing
access and a verified destination/public URL mapping before changing resource
read URLs. Do not substitute the private R2 S3 API endpoint for a public URL.

The migration command is the **data-copy stage only**: it does not itself
change worker configuration or remove legacy Azure support. The shared GitHub
worker already selects R2 transport as described above. A verified copy alone
does not establish compiler-cache hits, qualify all classifier builds, or
migrate public Maven/resource URLs. Inspect worker cache-hit and transport
evidence separately; public repository cutover is a distinct operation.

## Sonatype publication

The dispatchers retain the historical snapshot-versus-release switch:

- `deployToReleaseStaging=0` builds `snapshotVersion`, merges the selected logical matrix once, and publishes it to `https://central.sonatype.com/repository/maven-snapshots/`.
- `deployToReleaseStaging=1` rewrites the same source snapshot to `releaseVersion`, builds and merges the selected logical matrix, signs the merged repository with `GPG_PRIVATE_KEY`, and uploads it to the explicitly selected shared OPEN Sonatype compatibility staging repository. Closing and releasing that repository remain separate, manually approved operations; this workflow never requests automatic publication.
- `dryRun=true` builds and verifies a repository without signing or uploading to Sonatype. The repository is retained as an Actions artifact for seven days, including hidden directory contents. Use `workflow=all` for full Maven repository assembly. The dispatcher's default matrix still contains only four CPU base variants and is not a full release.

The release plumbing reuses `release/aws/build-platform.py` for version setup and `release/central/repository.py` for merge, signing, snapshot deployment, and release staging. `publishSourceRunId` recovers selected worker artifacts, not a full assembled repository: it does not reconstruct the Java reactor or apply full-matrix ownership. For a failed full assembly, rerun failed jobs in the original Actions run so the successful worker artifacts remain available. Publication tooling comes from the workflow revision; worker manifests must still match the immutable build source SHA and version.

Non-SNAPSHOT merges reject conflicting duplicate artifacts, rather than choosing the first POM or binary. Release verification additionally checks the `org.eclipse.deeplearning4j` namespace, POM coordinates, local parent closure, required POM metadata, main artifacts, and sources/javadoc attachments. Signing repeats these checks before invoking GPG. These are local prerequisite checks, **not** proof of full module/classifier coverage, effective Maven dependency resolution, signing validity, or Central namespace authorization.

Before Sonatype publication (and for verified dry runs), both native-worker publishers retain the merged Maven payload in the existing `dl4j-cache` R2 bucket under `deeplearning4j/releases/maven-payloads/<version>/<source SHA>/github-<run ID>-<attempt>/`. The archive contains only the repository and its manifest/checksum, not the workspace or credentials. Its uploaded bytes are downloaded and SHA-256 checked before the manifest completion marker is uploaded. R2 retention failure blocks publication. Preparation and verified retention run outside Sonatype upload concurrency; only a subsequent deployment job enters that queue and re-verifies the manifest, version, source SHA, and checksum before uploading. GitHub can replace pending deployment jobs even with `cancel-in-progress: false`; their payloads remain in R2, but canceled requests need explicit reviewed recovery, not an assumed FIFO retry. Temporary archives are cleaned up, with only one archive copy held at a time. The seven-day Actions handoff remains supplemental. Recovery from this archive is not yet automatic and does not repair previously expired payloads.

Snapshot publication checks every component before the first Maven upload. All classifiers currently advertised by Sonatype must be present locally; `tokenizers-native` and `tokenizers-native-preset` also require the minimum JVM set (`linux-x86_64`, `linux-arm64`, `windows-x86_64`, `macosx-arm64`) even when earlier partial metadata omitted it. Missing classifiers must come from verified same-source worker payloads, never an unrelated snapshot. This is a JVM dependency safeguard, not proof of full native coverage. The two merged-worker publishers and prebuilt GitHub Release snapshot publisher share `ossrh-upload-snapshots`, independent of staging inputs, to avoid overlapping metadata updates between these routes. This is not a repository-wide FIFO guarantee for other publication workflows.

Actual snapshot upload requires `CENTRAL_SONATYPE_TOKEN_USERNAME` and `CENTRAL_SONATYPE_TOKEN_PASSWORD`. Release staging also requires `GPG_PRIVATE_KEY` and `GPG_PASSPHRASE`. Verified worker build-only runs require R2 retention credentials, but do not require Sonatype or signing credentials. Secret names being configured does not prove the key is valid or the account can publish the namespace.

The root `central-release` profile generates sources and javadoc attachments. The separate `central-signing` profile signs during `verify`; it is used by Java-only release deployment, not by build-only runs. Native repository workers sign the merged repository with `repository.py`. Both publication paths default to manual Central review; no GitHub workflow requests automatic release.

For example, build one logical matrix for repository inspection **without uploading** (this is not a full release):

```bash
gh workflow run build-deploy-cross-platform.yml \
  --ref ag_new_release_updates_2 \
  -f workflow=build-deploy-linux-x86_64.yml \
  -f commitId=FULL_40_CHARACTER_SHA \
  -f deployToReleaseStaging=1 \
  -f releaseVersion=1.0.0-M3 \
  -f snapshotVersion=1.0.0-SNAPSHOT \
  -f dryRun=true
```

## Full-release readiness gate

`workflow=all` derives every native variant from the canonical release plan, rejects partial classifier filters, and runs the Python release contract suites before any native jobs start. A successful contract check is not a successful native build. The current plan and full-repository tests enumerate 69 variants, including explicit ARM64 CUDA 13.1 base, cuDNN, and compile coverage.

After all workers succeed, `full-repository.py`:

1. Requires exactly the canonical worker set, one immutable source SHA/version/run, matching plan digests, successful completion receipts, and attested classifier archives. Successful artifacts from earlier attempts of the same run may be reused.
2. Selects one declared owner for each shared native component. CPU base Linux owns CPU common, tokenizers, and SDX components; each CUDA version owns distinct backend/common coordinates such as `nd4j-cuda-12.9-backend-common`. It never resolves release conflicts by taking the first duplicate.
3. Builds the default Java reactor and its parent POMs from the same source in a fresh Maven repository seeded only with the attested native outputs. It then builds native, Vulkan, ZLUDA, and all three CUDA platform modules. Non-SNAPSHOT components must supply their generated sources and javadoc attachments.
4. Resolves each shipped binary independently using its installed POM, rejecting any DL4J dependency obtained remotely rather than produced by this run. This checks consumer resolution on the Linux assembly host; it does not certify every optional dependency or OS-activated Maven profile.
5. Emits `repository-manifest.json` with per-file owners, sizes, and SHA-256 hashes, verifies release metadata, and retains the repository under `merged-maven-repository-<version>/maven-repository/org/eclipse/deeplearning4j/`. Contract logs, effective reactor POMs, dependency-resolution evidence, and the manifest are retained for 90 days.

The full Maven run does not claim to package optional Spark/profile-only reactors, standalone SDK archives, or optional SDX AOT outputs. SDK payloads are excluded from full-run worker uploads to avoid duplicating them in the Maven assembly job.

Build-only qualification command (no signing, upload, tags, or automatic release):

```bash
gh workflow run build-deploy-cross-platform.yml \
  --ref ag_new_release_updates_2 \
  -f workflow=all \
  -f commitId=FULL_40_CHARACTER_SHA \
  -f deployToReleaseStaging=1 \
  -f releaseVersion=1.0.0-M3 \
  -f snapshotVersion=1.0.0-SNAPSHOT \
  -f dryRun=true
```

Release approval still requires a completed full run and inspection of its manifest, signing/key validity, Central namespace authorization, and measurement of the signed ZIP against Central's 1 GB bundle limit. The existing publisher rejects an oversized single bundle; component-preserving partitioning must be qualified if the assembled release exceeds that limit. A dry run proves none of the credential/Portal checks. Only an explicitly approved subsequent staging operation may upload a user-managed deployment; Central `VALIDATED` and human review are required before publication.

## Matrix maintenance

Add or change classifiers in the provider release plans first. Keep `release/github/workflow-matrix.json` limited to workflow-to-shard and shard-to-runtime mappings. `release/github/test_worker.py` rejects workflow rows that do not resolve to an explicit release-plan variant and checks the historically distinct Linux compile ISA classifiers.

### CUDA identity and qualification

Provider plans retain distinct CUDA 12.6, 12.9, and 13.1 build settings, versioned module/artifact identities, and classifier suffixes; ZLUDA remains on CUDA 12.9. Contract tests check every CUDA lane across all three providers. `change-cuda-versions.sh` selects the source build through POMs only: it must not rewrite immutable provider plans or workflow matrices. Do not publish under a different CUDA label, relax ownership/version assertions, or infer release availability from a local CUDA default. Passing Python contracts does **not** qualify `workflow=all`; a completed hosted full run and its inspected manifest are still required.

A normal dispatch sets `workflow` to the desired logical matrix ID and runs that complete canonical matrix. Partial reruns must set `targetedRetry=1` and provide one or more exact published classifier IDs in `classifiers`; filters are rejected otherwise. This keeps recovery of a failed classifier explicit without allowing an intended complete release run to silently omit base or another variant.

ZLUDA is selected by its published CUDA/ROCm classifier, such as `linux-x86_64-cuda-12.9-zluda-rocm-7.2.4`. Published worker IDs and Maven classifiers use single hyphens and are the only supported classifier interface.

These workflows run the shared worker locally on GitHub runners; they do not provision AWS, Azure, or GCP virtual machines.
