# ADR 0159: Delegation backends: oneDNN, oneDNN Graph, cuDNN, MIOpen, ACL, NNAPI, Accelerate

## Status

Mixed; each area below states its own. Derived registration is implemented in large part, and the completion
registry and the NORM region are implemented. The unified builder contract and capability certificates are
proposed and partly migrated.

This ADR states the idea, how it is implemented and the main decision of each area. The detail is in the developer
reference, [`docs/delegation-backends/`](../docs/delegation-backends/README.md). Consolidated 2026-12-11 from six
former ADRs plus the vendor-only parts of three KernelSpec ADRs; the originals are in git history
(`git show "aafc8b26e8:ADRs/<original file name>"`).

## Context

A delegation backend hands an op to a vendor library instead of compiling a kernel for it. About 171 hand-written
platform helper files re-decoded integer arguments, re-chose operand order and repeated admission, and 310
hand-written registrations repeated the same eight steps. Vendor capability was declared in hand tables, so the
real rules were found by failure. Hand-written vendor softmax, layer-norm and batch-norm helpers diverged from
native.

## Decision: the idea

The model is ADR 0141: a delegation backend is the vendor's op list plus automatic translation. It does not
compose rows, supply native regions or expand primitives. Within that:

1. **The inventory is the vendor's own op list.** Each entry is translated directly against a central semantic
   region, and each vendor has one backend declaration. Hand-written helpers are deleted per backend and per
   family (ADR-0159).
2. **Registration is derived.** Keyed vendor tables over the central KernelSpec vocabulary and one fixed
   admission stack replace per-op registration code (ADR-0155).
3. **Capability is a certificate.** What a vendor can do is derived from vendor authority and from execution,
   never from a hand table. KernelSpec rows define the candidate space; a certificate supplies the verdict
   (ADR-0164).
4. **A vendor result is never repaired natively.** Parity is bit-exact apart from the centrally declared
   transcendental and contraction bounds; there is no per-op bound class (ADR-0157).
5. **No software emulation inside a delegation lane.** A vendor lane admits what the vendor library does
   natively; anything else runs on another lane or as the native op (ADR-0184 and ADR-0200, in ADR 0141).

## How it is implemented

Paths are relative to `libnd4j/include/graph/`.

| Piece | What it is | Where |
|---|---|---|
| Backend declaration | One declaration per vendor: its op list and its translation entry points | `dispatch/DelegationBackend.h` |
| Derived registration | Builds the platform-helper registrations from the vendor tables; covers eager dispatch | `dispatch/DerivedDelegationHelper.h` and the per-vendor region mapping headers |
| Completions | The one central registry for constant outputs | `dispatch/DelegationCompletion.h` |
| Normalization | The central `NORM/1` region that vendor normalization entries translate against | `kernelspec/NormRegion.h` |
| Bounds | The only tolerances a vendor result is held to | `kernelspec/TranscendentalUlpBounds.h`, `ContractionUlpBounds.h` |
| Hand-written helpers | What derived registration replaces, family by family | `libnd4j/include/ops/declarable/platform/` |

## The areas

### 1. Vendor op inventories and the builder contract

Former ADR: 0159.
Detail: [01-op-inventory-and-builder-contract.md](../docs/delegation-backends/01-op-inventory-and-builder-contract.md).

This is the long one: the region vocabulary and its status, the inventory of each backend, the unified builder
contract, the centralized adapter primitives and the per-family conversions. Region and lane pairs are
delegate-only, with one translate route added for the sort family on MLX and StableHLO. ADR-0184 removed several
things from delegation after this ADR was written; the reference lists them first.

State: proposed (2026-10-30), amended by ADR-0184. The adapter primitives are implemented and verified. ACL and
Accelerate are hand-reviewed only, Accelerate's linear-algebra rows are unverified on a host, and MIOpen rows are
unverified on AMD hardware. Open: backward convolution and pooling directions, and rocSOLVER linear algebra.

### 2. Derived registration and capability certificates

Former ADRs: 0155, 0164.
Detail: [02-registration-and-certificates.md](../docs/delegation-backends/02-registration-and-certificates.md).

ADR-0155 keys vendor tables on the central vocabulary, gives each vendor one builder per family, and fixes the
admission stack centrally so that no vendor re-implements it. ADR-0164 replaces hand-declared capability with
certificates: admission consumes them and fails closed, and probes, persistence and vendor validation calls are
where they come from.

State: ADR-0155 is implemented in large part (2026-11-18). ADR-0164 has its design approved and the first two
migration steps done (NNAPI pinned compilation; ACL reshape validated through the vendor's own `validate`); the
certificate registry itself is still proposed.

### 3. Completions, the NORM region, the oneDNN source contract and vendor-only rules

Former ADRs: 0157, 0158, 0197, and the vendor-only parts of 0141, 0148 and 0201.
Detail: [03-completions-norm-and-vendor-rules.md](../docs/delegation-backends/03-completions-norm-and-vendor-rules.md).

ADR-0157 holds constant outputs in one registry and removes native repair of vendor results. ADR-0158 defines one
central normalization region as a pure projection, with the normalization kind derived and never guessed.
ADR-0197 rules that the pinned oneDNN 3.8.1 is patched and not bumped, because no release fixes the defect where
a failed compile poisons the primitive cache. The remaining sections are rules filed inside general KernelSpec
ADRs that apply to one vendor only.

State: ADR-0157 is implemented. ADR-0158 is proposed with its region implemented; the source does not settle
whether its dispatch hook is wired. ADR-0197 is proposed, and the source does not state whether the patch exists.

## Related ADRs

ADR 0141 (the KernelSpec model, admission and kernel selection), ADR 0098 (OpenVINO), ADR 0185 (MLX), ADR 0179
(numerics and the declared bounds), ADR 0010 (which vendor backends run in which CI tier).

## Code citations

Source code cites the former ADRs by number and anchor, for example `ADR-0159 §3w` or `ADR-0155 Section 9`. The
headings that carry those anchors are in the developer reference, and
[its index](../docs/delegation-backends/README.md#legacy-anchor-index) lists every cited anchor with its file and
heading.
