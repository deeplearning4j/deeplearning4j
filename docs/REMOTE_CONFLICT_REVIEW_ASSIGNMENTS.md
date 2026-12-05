# Conflict-review cohort assignments

Immutable master: `.kompile/process-output/c6a7a362-0479-4ce0-95e2-994b32e9b03c/proc-1087.log`, conflict paths at lines 2–247.
Shared rules/context: `docs/REMOTE_CONFLICT_REVIEW_BRIEF.md`.
All cohorts are read-only. No integration, builds, tests, code edits or push.
Every primary conflict has one owner; context/dependency reads may cross cohorts.

| Cohort | Primary area | Manifest line ranges (inclusive) | Paths |
|---|---|---|---:|
| A | Native arrays, buffer lifetime and ownership | 6–13, 58–59, 62 | 11 |
| B | DSP plan/cache/capture lifecycle and cuBLAS routing | 14, 17–19, 29–37, 50, 60 | 15 |
| C | Triton compilation, dispatch and emitter performance | 20–28 | 9 |
| D | Vulkan runtime, lowerings, caches and execution | 16, 38–46, 64–74 | 21 |
| E | Math, BLAS, attention/normalization and dtype contracts | 47–49, 51–56, 63, 77–80, 83–84, 86–87, 89, 115, 117, 119, 121–122, 126, 130, 134, 136, 141, 151–153, 159, 166, 177–181 | 39 |
| F | Indexing, gather/scatter, where and argument contracts | 81, 91, 103–114, 120, 127–128, 133, 138, 140, 144–145, 160–161, 169 | 25 |
| G | Thread-grid, sort/scans/segments, images and layout helpers | 15, 57, 61, 75–76, 82, 90, 92–96, 100–102, 123, 125, 129, 137, 146–150, 154–155, 158, 162–163, 168, 175 | 31 |
| H | Native recurrent/decode/sampling/RNG/dropout | 85, 88, 97–99, 116, 118, 124, 131–132, 135, 139, 142–143, 156–157, 164–165, 167, 170–174, 176, 182–183 | 27 |
| I | Java SameDiff compilation, sessions, gradients and serde | 184–192 | 9 |
| J | Java buffer/workspace/API/native-binding and factory contracts | 193–218 | 26 |
| K | LLM/VLM generation, KV state, model-cache and tuning context | 219–221 | 3 |
| L | Tests, build/compute/version/release configuration and ADR context | 2–5, 222–247 | 30 |
| **Total** | **246 paths, no intended gaps or duplicate primary assignments** | | **246** |

For every path reviewers must supply origin/bug/performance intent, local intent,
mechanical-versus-semantic classification, concrete recommendation, dependency,
confidence and validation gate. Relevant nonconflicting B→R changes and their
callers/tests are contextual evidence, not automatically certified integrations.
The parent checks coverage, independently audits decisive hunks and reconciles
cross-cohort recommendations before any merge edit. Missing/incomplete path
reviews remain explicitly open, never silently marked accepted.
