# KernelSpec Math DSL for TypeScript / JavaScript

Author custom DL4J ops and surgical math overrides in plain TypeScript or JavaScript and compile them directly into JSON v1 bundles consumed by `KernelSpecSideLoader` (C++ & Java). Zero runtime dependencies; runs natively on Node.js 22+ (`--experimental-strip-types`) and type-checks under strict TypeScript.

## Quick Start

```ts
import {
  Bundle,
  cumsum,
  fromJs,
  generateBundleTests,
  k,
  lastAxisHalvesKernel,
  matmul,
  mean,
} from "./src/index.ts";

// 1. Plain JS/TS elementwise op (Math.*, operators, ternary/if-else, automatic CSE 'let')
const customMish = fromJs((x: number) => x * Math.tanh(Math.log1p(Math.exp(x))), {
  name: "dsl_ts_mish_v1",
  dtypes: ["F32", "F64", "F16", "BF16"],
});

// 2. Surgical math override of an in-tree op (in-tree default restored on unload/reset)
const fastGelu = fromJs((x: number, alpha = 1.702) => x / (1.0 + Math.exp(-alpha * x)), {
  name: "gelu",
  override: "math",
});

// 3. Reduction (auto-decomposed into init / combine / finalize)
const rmsReduce = fromJs((x: number) => Math.sqrt(mean(x * x)), {
  name: "dsl_ts_rms_reduce_v1",
});

// 4. Cumulative scan
const myCumsum = fromJs((x: number) => cumsum(x), {
  name: "dsl_ts_cumsum_v1",
  dtypes: ["F32", "F64", "I32", "I64"],
});

// 5. Authored normalization (multi-pass + epilogue)
const rmsNorm = fromJs(
  (x: number, gain: number, eps = 1e-6) => (x / Math.sqrt(mean(x * x, -1, true) + eps)) * gain,
  { name: "dsl_ts_rmsnorm_v1" },
);

// 6. Last-axis halves fused LLM op (SwiGLU)
const swiglu = lastAxisHalvesKernel({
  name: "dsl_ts_swiglu_v1",
  body: (gate, up) => gate.mul(k.sigmoid(gate)).mul(up),
});

// 7. RowGraph composite (LoRA)
const lora = fromJs(
  (x: number, w: number, a: number, b: number, scale = 0.5) =>
    matmul(x, w) + matmul(matmul(x, a), b) * scale,
  { name: "dsl_ts_lora_v1", rank: 2 },
);

export const BUNDLE = new Bundle("my-ts-ops", [
  customMish,
  fastGelu,
  rmsReduce,
  myCumsum,
  rmsNorm,
  swiglu,
  lora,
]);
generateBundleTests(BUNDLE);
```

## CLI Compilation & Golden Test Generation

```bash
# Compile a TypeScript module and embed verified golden test vectors
node --experimental-strip-types tools/kernelspec_dsl_ts/src/cli.ts \
  tools/kernelspec_dsl_ts/examples/ts_kernels.ts \
  -o platform-tests/src/test/resources/kernelspec/ts_dsl_bundle.json \
  --with-tests

# Run unit tests (zero npm dependencies required on Node 22+)
node --experimental-strip-types --test tools/kernelspec_dsl_ts/test/dsl.test.ts
```

## Verifying & Loading in DL4J

```java
KernelSpecVerificationReport report = KernelSpecSideLoader.loadVerified(
    Path.of("ts_dsl_bundle.json"), null);
```
