# GitHub release worker cache: Cloudflare R2

Shared release workers explicitly select `--r2-cache`; R2 is the only remote
cache provider. They require repository
secrets `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY`; absence, embedded whitespace,
authentication failures, and malformed/missing dependency manifests fail rather
than selecting another provider. Surrounding secret whitespace is stripped and the
sanitized values are masked before use. Credentials never enter worker JSON.

Endpoint: `https://318204901782458555a243ad96f80e3f.r2.cloudflarestorage.com`

Bucket: `dl4j-cache`; signing region: `auto`.

## Cache contracts

* Compiler objects: sccache `disk,s3`, custom HTTPS endpoint, no AWS SSE header.
  Prefix remains `deeplearning4j/releases/compiler-cache/v1`.
* Toolchain archives, ccache-L0 snapshots, Maven third-party `.m2` repositories,
  managed `~/.libnd4j` dependency caches, patched `sccache` binaries, and mobile
  ARM Compute dep-caches: provider-neutral archive helper
  `release/github/dependency-cache.py` (wrapped for GitHub Actions by
  `release/github/r2-cache.py`), with `release/aws/cloud-io.py` S3 transport,
  using multipart streaming transfers. Prefix remains
  `deeplearning4j/releases/toolchain-cache/v1`.
* Managed LLVM/MLIR dependency snapshots: authenticated R2 manifest/index/archive
  reads under `deeplearning4j/releases/dependency-cache/v2`. Manifests copied from
  the decommissioned Azure account can contain an Azure `publicBaseUrl`; it is
  discarded, never followed. Object keys,
  digests and extraction attestations are preserved.
* `snapshotIdentityBackend: azure` is historical **identity metadata**, not a
  backend choice: ccache-L0 indexes originally hashed that field. Preserving it
  avoids abandoning copied snapshot keys. The shared driver rejects
  `compilerCache.backend: azure`; transports are S3/R2 (or GCS for the GCP controller).
* Patched sccache builds include `gha,azure,s3`. Only the compiled binary cache
  key changes; no compiler-object or archive namespace is invalidated. Release
  actions install only and do not start a GHA server or silently substitute an
  unpatched binary. Existing non-release GHA users retain their setup behavior.
* Kompile's GraalVM AOT image cache uses
  `deeplearning4j/releases/kompile-native-cache/v1`; the live namespace check
  covers the three DL4J namespaces only.

GitHub Actions cache (`actions/cache` and `actions/setup-java` `cache: maven`)
is forbidden across all workflows and actions in this repository: GitHub's 10 GiB
repository cap caused per-variant Maven caches to evict multi-hour LLVM/MLIR and
Triton dependency builds. Cloudflare R2 is the sole cache provider for every
compiler, toolchain, Maven, and dependency cache. The Azure release controller
and the one-time Azure-to-R2 migration workflow have been removed.

## Remote validation only

`Release cache contracts` runs on GitHub Linux, Windows and macOS runners, without
native release fanout. Linux also runs the existing full release contracts and
an authenticated R2 check: lists/HEADs each cache namespace, validates all
manifest index/archive references, and publishes/restores a small attested
`r2-transport-contract` archive. It adds content-addressed validation objects and
never deletes remote data. Logs are retained as workflow artifacts. These checks
do not claim native build or compiler hit-rate evidence; that requires the next
real release workers. No local tests, builds, or code generation are needed.
