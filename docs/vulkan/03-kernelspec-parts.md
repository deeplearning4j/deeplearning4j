# Vulkan backend developer reference: vulkan-only rules filed in KernelSpec ADRs

This file is detail for [ADR 0110](../../ADRs/0110%20-%20Vulkan%20backend.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|

## One Meta Emitter: parts specific to this backend (ADR-0141)

Filed in former ADR-0141, whose general text is in the KernelSpec developer reference (`docs/kernelspec/`, indexed from ADR 0141).
These parts apply to this backend only.

### Vulkan legacy reduction carrier (ADR-0141 M3)

REDUCE rows cover every legacy reduction identity and route to `KernelExprReduceToSpirv`. The legacy
`ReduceNDToSpirv`, its recipes and the `VulkanKernelFamily::REDUCTION` carrier are deleted.

## DenseRecurrenceContract for GEMM-based recurrent cells: parts specific to this backend (ADR-0148)

Filed in former ADR-0148, whose general text is in the KernelSpec developer reference (`docs/kernelspec/`, indexed from ADR 0141).
These parts apply to this backend only.

### Vulkan (Decision 7)

`lowerVulkanDenseRecurrence` is hardcoded to `lstmLayer` and has not adopted Decision 4. `vulkanDenseRecurrenceContractForSlot` declines `kind != LSTM_LAYER`. The lowering has no native slot, so the recorder stamps values as MLIR attributes (`nd4j.dense_recurrence_flags`, a 19-bit i64 mask; `nd4j.dense_recurrence_scalar0`..`scalar6`, f64).

## Staged Lowering Pipeline and DSP Plan Integration: parts specific to this backend (ADR-0135)

Filed in former ADR-0135, whose general text is in the KernelSpec developer reference (`docs/kernelspec/`, indexed from ADR 0141).
These parts apply to this backend only.

### Vulkan recorder (ADR-0135 §12)

Vulkan stays a recorder outside `GraphBackend` and must not be forced into that shape. It fails closed
(ADR-0110); rejection reasons come from `opIsRecordable` over spec-generated capability records (ADR-0116 P2).
After parity, one spec-driven elementwise pattern replaces the `*ToSpirv` and `*CallbackFor` families (over 2,500 lines).
