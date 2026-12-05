# ADR 0164: Backend capability certificates from vendor authority

## Status

Proposed (design approved 2026-11-09). The first two steps of the migration are implemented
(NNAPI pins every compilation to one classified device; ACL RESHAPE admission calls
`NEReshapeLayer::validate`); everything else below is not yet built.

## Context

Which op, dtype, rank, layout and placement a backend executes -- and with what numerics -- is
today largely *declared by hand*: `ProgramApiMapping` constraints in each vendor's `*Ops.cpp`
`delegate()` table (oneDNN 62 rows, ACL 31, cuDNN 83, MIOpen 46, Accelerate 49),
`VendorPrimitive::capability()` if-chains, adapter `admit()` rules (`VendorOperandRule`,
`aclOperandRule`, oneDNN `operandRejection`), lane legality tables (`ExprLaneTable`,
`TensorLaneTable`, `*LaneMetadata.h`), emitter catalogs (Triton ~148 rows, Vulkan ~289 rows) and
trait checks (`LaneWholeSpace`, `HasOutputRead`). ADR-0141 organises these as one op table plus
per-backend legality predicates; the predicates themselves are still our assertions.

We keep discovering the real rules by failure. In one week:

- OpenVINO's CPU plugin silently narrowed i64 to i32 (`ConvertPrecision`, driven by the literal
  `precisions_map` in the vendored 2026.0.0 `transformation_pipeline.cpp:511-520`).
- Triton CPU rejected scalar bf16 `tt.load`/`tt.store` inside `TritonToTritonCPU`.
- MLIR's `FoldContiguousGather` folded a rank-0 gather base into an invalid `vector.load`.
- oneDNN and ACL select were declared "BOOL condition only" by hand.
- OpenVINO's `loadScratch`/`storeScratch` were throwing stubs indistinguishable, to a SFINAE
  existence check, from real support.
- NNAPI non-accelerator builds compiled with `ANeuralNetworksCompilation_create`, letting Android
  partition the model onto its CPU implementation.

### Why admission misses these

`EmissionProbe.h` (ADR-0141 Phase 2) is the one place a verdict is derived by running a lane's
real code, and it is wired into admission (`admitSlot` -> `probeRowEmission`). By design every
lane's probe stops at "build disposable IR, run that IR's structural verifier, discard":

| Lane | Probe reaches | Probe never reaches |
|---|---|---|
| Triton | `mlir::verify` of the Triton module | `TritonToTritonCPU`, LLVM lowering, PTX |
| Vulkan / Level Zero | `mlir::verify` of SPIR-V dialect IR | `mlirToSpirv`, shader module / pipeline creation |
| OpenVINO | `ov::Model` construction (`validate_and_infer_types`) | `compile_model` and its transformation pipeline |
| oneDNN Graph / ACL | partition build / `configure()` | execution |
| NVRTC / PTX | source text generation | `nvrtcCompileProgram` |

All of the bugs above live past that boundary. The semantic-proof infrastructure that does
execute (`KernelPrimitiveConformance`, `DelegationCatalogParityTest`,
`KernelSpecLaneRowParityTest`, the `KernelLaneCoverage` census) is report-only: none of it feeds
admission. The shared sample generator (`ReferenceSampleInstance.cpp`) draws small finite values;
there is no adversarial-value generator.

## Decision

Backend capability is a **certificate** derived from the backend's own authority and from
execution, never from a hand table. KernelSpec rows define the *candidate space*
(row x dtype x rank bucket x placement); a certificate supplies the *verdict*.

### Certificate

```
CapabilityCertificate {
  subject:        EmissionProbe's ProbeKey (row identity, program kind, lane, dtype signature,
                  rank buckets, runtime-state shape, wholeSpace, slot args) -- reused verbatim
  device:         lane engine + device identity + capability tuple (e.g. Vulkan's
                  {apiVersion, fp16, storage16, fp64, int64, int8}; oneDNN's effective ISA;
                  OpenVINO device full name + plugin build; NNAPI name/type/version/feature level)
  libraryVersion: the version actually linked at runtime (cudnnGetVersion, miopenGetVersion,
                  dnnl_version, ov::get_openvino_version, ...) -- never a configure-time header regex
  recipeRevision: our lowering/patch identity (Triton recipe revision + patch-set hash,
                  LIBND4J_VULKAN_LOWERING_ABI, ...)
  tier:           STRUCTURAL | NUMERIC_SAMPLED | NUMERIC_ANALYTIC
  verdict:        ADMIT | DECLINE(reason) | UNPROVEN
  evidence:       probe kind, tolerance, sample seed, adversarial value classes actually sampled
  provenance:     ADMISSION_PROBE | CONFORMANCE_RUN | PRODUCTION_FAILURE, timestamp, source citation
}
```

- **STRUCTURAL**: the vendor's own admission or build entry point accepts the subject
  (`primitive_desc` construction, `NE*::validate`, `partition::is_supported`,
  `getSupportedOperationsForDevices`, a real compile through the full pipeline).
- **NUMERIC_SAMPLED**: a real compile + execute on the device agrees with the native reference
  within the row's documented bound, over a sample set that must include the adversarial classes
  (NaN, +/-Inf, +/-0, subnormals, dtype extremes, index edges). The certificate records which
  classes were sampled, so a pass is never mistaken for coverage of a class that was not drawn.
- **NUMERIC_ANALYTIC**: reviewed, versioned facts that sampling cannot prove (value-range bounds
  such as OpenVINO's i32 divide being exact below 2^24, `MatmulContractionBound` error bounds,
  parsed vendor tables). Never promoted to "proven for all inputs" by a sampled pass.

### Admission consumes certificates fail-closed

- `ADMIT`, with device, library version and recipe revision matching the live environment
  exactly: admit.
- `DECLINE`, `UNPROVEN`, a missing certificate or any key mismatch: **decline** -- the same path
  as today's capability decline. Never a fallback to native or another lane, never a silent
  narrowing, never speculative execution "to see". A key mismatch is a cache miss that schedules a
  re-probe (structural: immediately; sampled: the next probe run), mirroring ADR-0093's plan-cache
  version handling.
- An `ADMIT` requires a STRUCTURAL certificate where the backend has a vendor authority, plus a
  NUMERIC_SAMPLED certificate for any subject whose numerics the structural query does not speak
  to (most of them -- see the table below).

### One probe interface per backend

```
CertificateEvidence probeStructural(ProbeKey, DeviceIdentity);
CertificateEvidence probeSampled(ProbeKey, DeviceIdentity, SampleSpec adversarialSet);
CertificateEvidence analyticFacts(ProbeKey);
```

`probeStructural` extends `EmissionProbe` past its current boundary to the vendor's real build
entry point; `probeSampled` is the conformance runner turned into a certificate producer;
`analyticFacts` holds parsed or reviewed tables.

### Where probes run, and persistence

- Structural probes run at first use (and in CI), are cheap, and are cached in an on-disk tier added
  to `EmissionProbe`'s process cache, using the hashing and ABI-literal discipline of the Vulkan
  SPIR-V cache (ADR-0115).
- Sampled probes need the real device: a per-device-class CI job over the pinned library versions
  (ADR-0102's accelerator tiers name the devices), publishing certificates with the build, plus
  first-use probing on hardware CI has not seen. Until a sampled certificate exists the subject is
  `UNPROVEN` and declines.
- Analytic facts are generated at build time where a vendor table exists (OpenVINO
  `precisions_map`, NNAPI's per-operation operand tables in the NDK `NeuralNetworksTypes.h`) with a
  version guard that fails the build when the pinned version moves and the table no longer parses.

### Vendor authority per backend (grounded against the vendored sources and vendor documentation)

| Backend | Structural authority | What it does not prove | Sampled tier | Analytic source |
|---|---|---|---|---|
| oneDNN eager | `primitive_desc` construction (`dnnl_unimplemented`), `dnnl_get_effective_cpu_isa` | rounding, accumulation order | required for numerics | f64-unsupported facts become construction probes |
| oneDNN Graph | `partition::is_supported()` / `get_partitions()` (already called) | numerics | required for numerics | -- |
| OpenVINO CPU | `Core::query_model` as a cheap pre-filter only (publicly reported to over-report support); `compile_model` + `get_runtime_model()` runtime precisions | `query_model` answers placement, not precision narrowing | required | build-time parse of `precisions_map` |
| ACL | static `NE*::validate()` | exactness | required for numerics | ARM errata, diffed on version bump |
| NNAPI | `getSupportedOperationsForDevices` against the one selected device | numerics, delegate partitioning beyond the pinned device | required | NDK `NeuralNetworksTypes.h` operand tables |
| cuDNN | `check_support()` is STRUCTURAL only: engines are reported to pass it and fail at `build_plan`/finalize; ADMIT needs a successful plan build | numerics | required | runtime `cudnnGetVersion()` |
| MIOpen | solution count; `miopenFind*Algorithm` already executes | -- | Find results are sampled-grade | runtime `miopenGetVersion()` |
| CUDA / NVRTC | `cudaGetDeviceProperties` / `cudaDeviceGetAttribute`; `nvrtcCompileProgram` as the probe | numerics | required | published compute-capability feature tables |
| Triton (GPU, CPU) | full `TritonToTritonCPU` / TTGIR / LLIR compile of the probe module (the bf16 and rank-0 gather bugs live only there) | numerics | required | upstream release notes, diffed on pin bump |
| MLIR (CPU, Vulkan, Level Zero) | `applyPartialConversion` legality; `mlirToSpirv` + shader module creation | numerics | required | -- |
| Vulkan | `vkGetPhysicalDeviceFeatures2`/`Properties2` chains, format properties, subgroup properties, cooperative-matrix properties (vendored, not yet queried) | driver miscompiles (ADR-0115 records one) | required, keyed by driver version | -- |
| PJRT / StableHLO | `PJRT_Client_Compile`; device-description minimum supported StableHLO version | numerics | required | VHLO compatibility windows |
| MLX, Accelerate/BNNS, Hexagon | none (device presence only) | everything | the only truthful tier | documented dtype lists, reviewed |

NNAPI is deprecated as of Android 15 in favour of LiteRT delegates; NNAPI work stops at the
correctness fix plus the operand-table parse.

### Reference-lane libm leaves: CPU/CUDA/Vulkan get a stronger oracle than a certificate; this schema stays the fallback for everyone else

ADR-0141's W-next entry (2026-11-09) added `graph/reference/ReferenceLibmAuthority.{h,cpp,cu}`:
on CPU and CUDA/NVRTC the reference lane's libm leaves (EXP, LOG, TANH, ..., POW, ATAN2, FMOD --
the full `refLibmUnaryAt`/`refLibmBinaryAt` set) now source the exact `sd::math::sd_*` value
native's own op calls, on the same host process, every evaluation -- a real re-run, not a
pre-recorded fact, so it needs no certificate entry at all (it is already stronger than
`NUMERIC_SAMPLED`: continuous, not periodic). On Vulkan the same leaves replay the real native
`DeclarableOp` through `VulkanEagerExecutor`'s own production lowering (`graph::newLegacySlotOp`
+ `DeclarableOp::execute`), which is the CUDA / NVRTC row's own method (`nvrtcCompileProgram` as
the probe) generalized to "compile/lower and run the real thing," not a new mechanism.

This does **not** retire the `NUMERIC_ANALYTIC`/`NUMERIC_SAMPLED` tiers for this subject family.
Any backend that cannot re-run a real native op from the host process for a leaf -- Vulkan's own
*composed f64* transcendentals specifically (`VulkanF64Math.cpp`; GLSL.std.450 has no f64 variant,
so the "native op" for f64 is itself an emitted KernelSpec lane, not a vendor intrinsic, and the
replay above only proves Vulkan's own f32/f16 path), TPU/PJRT (no reference-lane oracle exists
yet, ADR-0141 W1's `isPhaseOneKind` allow-list), or any future backend without an eager
`DeclarableOp::execute` path -- still needs the `(mathLibraryId, leaf, computeType)`-keyed
`NUMERIC_ANALYTIC` certificate this ADR already defines (`/tmp/libm-divergence-policy-design.md`'s
"Option A"), not a bespoke one-off mechanism. Keep both: CPU/CUDA/Vulkan-f32 get the real-op
oracle because they can; everything else keeps declaring what it cannot sample.

**2026-11-10 addendum: a value-range `NUMERIC_ANALYTIC` fact is how MLX-GPU `EXP`'s subnormal
flush should resolve once this schema is built.** `MlxKernelExprLane.cpp:1505`
(`.nativeWholeSlotRow(ExprOp::EXP)`) still calls `mx::exp` directly on MLX's GPU (Metal) device,
which flushes a result below `2^-126` to zero instead of native's correctly-rounded subnormal
(ADR-0141's 2026-10-16 and 2026-11-10 entries). This is exactly this ADR's own MLX row ("none
(device presence only) / everything / the only truthful tier / documented dtype lists,
reviewed") plus a value-range fact shaped like the OpenVINO i32-divide example already given for
`NUMERIC_ANALYTIC` -- "exact except where |result| < 2^-126" -- NOT a `NUMERIC_SAMPLED` fact,
because the failure is deterministic and analytically known (a hardware FTZ floor), not something
sampling could falsify or confirm more cheaply than reading the vendor's own FP32 behavior.
Until this ADR's certificate registry exists as real code (still "Proposed" as of this
addendum), the fact is recorded in prose only (ADR-0141's 2026-11-10 entry); the comparison this
ADR's fail-closed admission would otherwise perform is, today, already performed implicitly by
`KernelCatalogComparison.assertRawBitExact`'s unconditional bit comparison for this
non-CONTRACT row, so no production path silently admits the flushed result as correct in the
interim.

### Migration order

1. Vulkan -- add cooperative-matrix enumeration; extend the certificate key with device identity.
2. oneDNN -- replace frozen capability comments with `primitive_desc` construction probes.
3. ACL -- `validate()` before every `configure()` (RESHAPE done).
4. oneDNN Graph and MLIR legality -- persist the verdicts they already compute.
5. NNAPI -- pinned-device compilation for every build (done); operand-table parse.
6. OpenVINO -- `precisions_map` parse first, then `query_model` pre-filter and the
   `compile_model` + runtime-model probe.
7. PJRT -- minimum-StableHLO-version pre-filter.
8. Triton -- the full-compile structural probe (highest value: two real bugs lived there).
9. MIOpen, then cuDNN -- runtime version keys first; cuDNN plan-build probe.
10. MLX, Accelerate/BNNS, Hexagon -- sampled certificates only.

The adversarial `SampleSpec` generator is a prerequisite for every sampled certificate and is built
first, alongside step 1.

A hand-declared rule is deleted only when the certificate that replaces it is produced and
consumed for that backend; stable seams (`ProbeKey`, `ProgramApiMapping`, `VendorOperandRule`,
lane legality) are the integration points, not today's per-row tables, which ADR-0141 and
ADR-0159 are still shrinking.

## Consequences

- Admission stops trusting our own descriptions of vendor behaviour; a vendor upgrade that adds or
  removes support is discovered by re-probing rather than by a production failure.
- Structural probes that reach the real compile pipeline cost more than today's verify-only
  probes; the on-disk cache keyed by library version and recipe revision amortises them.
- Sampled certificates need device time per (row, dtype, device, version); until one exists the
  subject declines. Coverage reports (ADR-0151) show `UNPROVEN` distinctly from `DECLINE`,
  preserving `KernelLaneCoverage`'s `DEVICE_BUILD_UNVERIFIED` distinction.
- Value-range facts stay analytic and reviewed; sampling never promotes them.
- cuDNN and MIOpen certificates are only meaningful once the runtime-linked version is the key
  (cuDNN's version is currently detected from installed headers at configure time; MIOpen's pin
  sits in an unreached CMake block).

## Related

ADR-0141 (one meta emitter, admission == build; `EmissionProbe`), ADR-0151 (coverage reporting),
ADR-0159 (delegation inventory), ADR-0115 (Vulkan SPIR-V and pipeline disk cache), ADR-0093 (DSP
plan disk persistence), ADR-0102 (accelerator CI tiers).
