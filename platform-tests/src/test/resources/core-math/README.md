# Vendored CORE-MATH: the test-only correctly rounded oracle

This directory is the independent correctly rounded (CR) reference that ADR-0179 decision 4 calls for. It is the one
reference shared by:

- the ADR-0196 binary32 log2 / log10 exhaustive sweep;
- the ADR-0196 amendment A1 binary32 tanh exhaustive sweep.

**Test-only.** Nothing here is compiled into, linked into or shipped with any product library or artifact (libnd4j,
the backends, nd4j jars). The only consumer is `core_math_oracle.py`, which builds a separate shared object under
`platform-tests/target/` for a sweep probe running in its own process. This follows the precedent of the native probes
in `src/test/resources/dsp/` (`VulkanProductionEvidenceTest`, `IArgVariantConcurrencyTest`).

## Pin

| | |
|---|---|
| Project | CORE-MATH, https://core-math.gitlabpages.inria.fr/ |
| Source | https://gitlab.inria.fr/core-math/core-math |
| Commit | `f83ac5e3483a8fcb82a051f0efdf7f1f408dd617` (2026-11-24, "[atan2f] fix another case") |
| License | MIT, https://spdx.org/licenses/MIT |
| License text | `LICENSE` in this directory (upstream root `LICENSE`, blob `62c22f7a59ee16fdab81e892ce572ef275d782b6`), and each source file's own header |

## Files pulled (verbatim, unmodified)

| Here | Upstream path at the pin | Upstream git blob | Function |
|---|---|---|---|
| `LICENSE` | `LICENSE` | `62c22f7a59ee16fdab81e892ce572ef275d782b6` | license text |
| `binary32/logf.c` | `src/binary32/log/logf.c` | `9ab98f14e7c41662e25a86891b59331761eb1390` | `cr_logf` |
| `binary32/log2f.c` | `src/binary32/log2/log2f.c` | `250225e9acd2f22efed67c7c0cc5847d5cddc479` | `cr_log2f` |
| `binary32/log10f.c` | `src/binary32/log10/log10f.c` | `cd254163d492985564a530cbe433dfd5583572af` | `cr_log10f` |
| `binary32/tanhf.c` | `src/binary32/tanh/tanhf.c` | `299edcc19a9beda4ed017b193b4153e048aa0d6b` | `cr_tanhf` |

The upstream blob id is the git SHA-1 of the file's bytes, so `core_math_oracle.py --verify` proves every vendored
file is byte-for-byte the pinned upstream file. It also checks that each source still carries its MIT permission
notice (ADR-0179 decision 4's "per-file headers checked"). A mismatch fails the verification and the build.

**binary64 is not vendored.** ADR-0179 (`:78`) specifies "F64 worst-case lists" for binary64, not a CORE-MATH sweep.
ADR-0196's binary64 validation is its corpus (specials, reduction boundaries, Lefèvre-Muller worst cases).

## Use

```
python3 platform-tests/src/test/resources/core-math/core_math_oracle.py --verify
python3 platform-tests/src/test/resources/core-math/core_math_oracle.py --build platform-tests/target/core-math-oracle
```

`--build` first verifies, then compiles the four sources with the host C compiler (`$CC`, default `cc`) into
`libcoremath_oracle.so`, exporting `cr_logf`, `cr_log2f`, `cr_log10f` and `cr_tanhf`. It records the exact command
and compiler version in `build.log` next to the library. Flags: `-O2 -std=gnu11 -fPIC -shared -fno-fast-math
-ffp-contract=off -lm`. These sources use only explicit `__builtin_fmaf` where they need a fused operation, so no
contraction is needed and the project's no-contraction convention holds.

## Updating the pin

Change the commit above, re-fetch each file from the new commit, and update both the blob column here and
`PINNED_FILES` in `core_math_oracle.py` in the same change. Never edit a vendored source by hand.
