# Vulkan backend developer reference

Detail for [ADR 0110](../../ADRs/0110%20-%20Vulkan%20backend.md). Read the ADR first: it states the idea, the main decisions and how they are
implemented. These files hold what a developer needs when working inside the area: the rules and invariants,
the contracts, the named types and files, the per-case decisions, the implementation state and the open work.

## Files

| File | Area | Former ADRs |
|---|---|---|
| [01-backend-devices-and-java-layer.md](01-backend-devices-and-java-layer.md) | The backend, device management, the Java layer, kernels and test evidence | 0110, 0111, 0112 |
| [02-disk-caches-and-abi.md](02-disk-caches-and-abi.md) | SPIR-V and pipeline disk caches and the lowering ABI hash | 0115, 0192 |
| [03-kernelspec-parts.md](03-kernelspec-parts.md) | Vulkan-only rules filed in KernelSpec ADRs | 0141, 0148, 0135 |

## Keeping this current

A change to a rule goes in the section that states it. State the current rule, not the history. A change to
the idea or to a main decision also goes in the ADR. When a code comment cites a decision, cite a heading
that exists here or in the ADR.

## Legacy anchor index

Source code cites the former ADRs by number and often by an anchor. Each anchor cited from code is listed
here with the file and the heading that hold its content. A row without a file is a redirect to another
ADR.

| Legacy anchor | Citations | File | Heading |
|---|---|---|---|
| ADR-0192 section 4 | 18 | [02-disk-caches-and-abi.md](02-disk-caches-and-abi.md) | 4. Crossings: observation sinks and runtime oracles (ADR-0192 section 4) |
| ADR-0192 section 2 | 1 | [02-disk-caches-and-abi.md](02-disk-caches-and-abi.md) | 2. Emitter and dispatch are separate directories (ADR-0192 section 2) |
| ADR-0111 §2 | 11 | [01-backend-devices-and-java-layer.md](01-backend-devices-and-java-layer.md) | Memory and buffers (ADR-0111 §2) |
| ADR-0111 §6 | 4 | [01-backend-devices-and-java-layer.md](01-backend-devices-and-java-layer.md) | DSP integration (ADR-0111 §6) |
| ADR-0111 §3 | 4 | [01-backend-devices-and-java-layer.md](01-backend-devices-and-java-layer.md) | Array-aware legacy execution (ADR-0111 §3) |
| ADR-0111 §4 | 3 | [01-backend-devices-and-java-layer.md](01-backend-devices-and-java-layer.md) | Constant, shape, TAD and RNG state (ADR-0111 §4) |
| ADR-0111 §7 | 1 | [01-backend-devices-and-java-layer.md](01-backend-devices-and-java-layer.md) | Capability masks for testing (ADR-0111 §7) |
| ADR-0111 Phase 2 | 1 | [01-backend-devices-and-java-layer.md](01-backend-devices-and-java-layer.md) | Memory and buffers (ADR-0111 §2) |
| ADR-0112 T2 | 10 | [01-backend-devices-and-java-layer.md](01-backend-devices-and-java-layer.md) | DSP integration evidence (ADR-0112 T2) |
| ADR-0112 §1 | 6 | [01-backend-devices-and-java-layer.md](01-backend-devices-and-java-layer.md) | Java backend (ADR-0112 §1) |
