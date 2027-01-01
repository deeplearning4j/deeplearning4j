// Copyright (c) Eclipse Deeplearning4j
// SPDX-License-Identifier: Apache-2.0
// Example TypeScript functions compiled automatically to KernelSpec SideLoader JSON v1.

import {
  Bundle,
  cumsum,
  fromJs,
  generateBundleTests,
  k,
  lastAxisHalvesKernel,
  matmul,
  mean,
} from "../src/index.ts";

export function tsMish(x: number): number {
  return x * Math.tanh(Math.log1p(Math.exp(x)));
}

export function tsClampTernary(x: number, lo = -1.0): number {
  return x >= lo && x <= 2.0 ? x : x < lo ? lo : 2.0;
}

export function tsRmsReduce(x: number, axis: number | null = null, keepdims = false): number {
  return Math.sqrt(mean(x * x, axis, keepdims));
}

export function tsCumsum(x: number, axis = -1): number {
  return cumsum(x, axis);
}

export function tsRmsNorm(x: number, gain: number, eps = 1e-6): number {
  return (x / Math.sqrt(mean(x * x, -1, true) + eps)) * gain;
}

export const tsSwigluHalves = lastAxisHalvesKernel({
  name: "dsl_ts_swiglu_v1",
  dtypes: ["F32", "F64"],
  body: (gate, up) => gate.mul(k.sigmoid(gate)).mul(up),
  referenceFn: (a: unknown, b: unknown) => {
    const ga = Number(a);
    const gb = Number(b);
    return (ga / (1.0 + Math.exp(-ga))) * gb;
  },
});

export function tsLoraLinear(x: number, w: number, a: number, b: number, scale = 0.5): number {
  return matmul(x, w) + matmul(matmul(x, a), b) * scale;
}

export const BUNDLE = new Bundle("ts-dsl-example-bundle", [
  fromJs(tsMish, { name: "dsl_ts_mish_v1", dtypes: ["F32", "F64", "F16", "BF16"] }),
  fromJs(tsClampTernary, { name: "dsl_ts_clamp_v1", dtypes: ["F32", "F64"] }),
  fromJs(tsRmsReduce, { name: "dsl_ts_rms_reduce_v1", dtypes: ["F32", "F64"] }),
  fromJs(tsCumsum, { name: "dsl_ts_cumsum_v1", dtypes: ["F32", "F64", "I32", "I64"] }),
  fromJs(tsRmsNorm, { name: "dsl_ts_rmsnorm_v1", dtypes: ["F32", "F64"] }),
  tsSwigluHalves,
  fromJs(tsLoraLinear, { name: "dsl_ts_lora_v1", dtypes: ["F32", "F64"], rank: 2 }),
]);

generateBundleTests(BUNDLE);
