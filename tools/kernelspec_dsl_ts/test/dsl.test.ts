// Copyright (c) Eclipse Deeplearning4j
// SPDX-License-Identifier: Apache-2.0
// Unit tests for the TypeScript / JavaScript KernelSpec Math DSL, converter, and golden tester.

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "node:test";
import {
  Bundle,
  convEpilogueKernel,
  cumprod,
  cumsum,
  elementwiseKernel,
  evalExprJson,
  fromJs,
  generateBundleTests,
  k,
  lastAxisHalvesKernel,
  lossKernel,
  matmul,
  matmulEpilogueKernel,
  mean,
  normKernel,
  policyRule,
  positionBiasKernel,
  reductionKernel,
  rewriteRule,
  rotationKernel,
  scanKernel,
  shapeMappedKernel,
  tuningRule,
  verifyBundleJs,
} from "../src/index.ts";
import { BUNDLE as EXAMPLE_BUNDLE } from "../examples/ts_kernels.ts";

describe("KernelSpec TypeScript DSL", () => {
  it("compiles plain Math.* expressions and hoists shared local variables via CSE 'let'", () => {
    const fn = (x: number, kScale = 1.702): number => {
      const z = Math.exp(-kScale * x);
      return (x * z) / (1.0 + z);
    };
    const op = fromJs(fn, { name: "ts_cse_test_v1", dtypes: ["F32", "F64"] });
    assert.equal(op.category, "UNARY_ELEMENTWISE");
    assert.equal(op.numInputs, 1);
    assert.equal(op.scalars?.length, 1);
    assert.equal(op.scalars?.[0].name, "kScale");
    assert.equal(op.scalars?.[0].default, 1.702);
    assert.ok(op.body?.let, "expected CSE 'let' table for reused subexpression z");
    assert.ok(Object.keys(op.body!.let!).length >= 1);

    const bundle = new Bundle("cse-test", [op]);
    bundle.verifyElementwise("ts_cse_test_v1", [[-2.0, -0.5, 0.0, 0.75, 2.5]]);
    bundle.verifyElementwise("ts_cse_test_v1", [[-1.5, 0.25, 1.5]], [0.85]);
  });

  it("supports ternary, if/else, comparisons, and override modes", () => {
    const clipped = fromJs(
      function clampOverride(x: number, lo = -1.0, hi = 1.0): number {
        if (x < lo) {
          return lo;
        } else if (x > hi) {
          return hi;
        } else {
          return x;
        }
      },
      { name: "tanh", override: "math", dtypes: ["F32", "F64"] },
    );
    assert.equal(clipped.override, "math");
    assert.equal(clipped.scalars?.length, 2);
    const bundle = new Bundle("override-test", [clipped]);
    bundle.verifyElementwise("tanh", [[-3.0, -1.0, 0.0, 0.5, 4.0]]);
    bundle.verifyElementwise("tanh", [[-3.0, -0.2, 0.8, 4.0]], [-0.5, 0.5]);
  });

  it("auto-lowers reductions, scans, authored norms, and RowGraph composites via fromJs", () => {
    const redOp = fromJs((x: number) => Math.sqrt(mean(x * x)), { name: "ts_rms_red" });
    assert.equal(redOp.category, "REDUCTION");
    assert.equal(redOp.shapeRule, "REDUCE");
    assert.ok(redOp.reduction?.init);
    assert.ok(redOp.reduction?.combine);
    assert.ok(redOp.reduction?.finalize);

    const scanAdd = fromJs((x: number) => cumsum(x), { name: "ts_scan_add" });
    assert.equal(scanAdd.category, "SCAN");
    assert.equal(scanAdd.scanArgs?.monoid, "ADD");

    const scanMul = fromJs((x: number) => cumprod(x), { name: "ts_scan_mul" });
    assert.equal(scanMul.scanArgs?.monoid, "MUL");

    const normOp = fromJs(
      (x: number, gain: number, eps = 1e-6) => (x / Math.sqrt(mean(x * x, -1, true) + eps)) * gain,
      { name: "ts_rms_norm" },
    );
    assert.equal(normOp.category, "NORMALIZATION");
    assert.equal(normOp.numInputs, 2);
    assert.equal(normOp.normAuthored?.numParams, 1);
    assert.equal(normOp.normAuthored?.program.passes.length, 1);

    const compOp = fromJs(
      (x: number, w: number, a: number, b: number, scale = 0.5) =>
        matmul(x, w) + matmul(matmul(x, a), b) * scale,
      { name: "ts_lora", rank: 2 },
    );
    assert.equal(compOp.category, "MATMUL");
    assert.equal(compOp.shapeRule, "ROW_GRAPH_PROPAGATE");
    assert.equal(compOp.composite?.realInputs, 4);
    assert.equal(compOp.composite?.nodes.length, 5);
    assert.deepEqual(compOp.composite?.nodes[0].iArgs, [0, 0]);
  });

  it("builds all extended KernelSpec op families and advanced Expr nodes", () => {
    const loopExpr = k.boundedLoop(8, [k.const(0.0), k.inputVar(0)], (acc, cur) => [
      acc.add(cur),
      cur.mul(0.5),
      cur.gt(0.01),
    ]);
    const loopOp = elementwiseKernel({
      name: "ts_loop_v1",
      numInputs: 1,
      body: () => k.loopResult(loopExpr, 0).convert("F32").bitcast("I32"),
    });
    assert.ok(loopOp.body?.let);

    const red = reductionKernel({
      name: "ts_l1_v1",
      init: 0.0,
      combine: (acc, x) => acc.add(x.abs()),
      identity: "ZERO",
    });
    const scan = scanKernel({ name: "ts_scan_max_v1", monoid: "MAX" });
    const halves = lastAxisHalvesKernel({
      name: "ts_geglu_v1",
      body: (a, b) => a.mul(k.erf(a.mul(Math.SQRT1_2)).add(1.0).mul(0.5)).mul(b),
    });
    const mm = matmulEpilogueKernel({ name: "ts_mm_relu_v1", body: (acc) => k.relu(acc) });
    const conv = convEpilogueKernel({ name: "ts_conv2d_v1", expansion: "CONV2D", spatialRank: 2, body: (acc) => k.relu(acc) });
    const rot = rotationKernel({
      name: "ts_rope_v1",
      elementFn: (a, b, c, s) => a.mul(c).sub(b.mul(s)),
      angleFn: (pos, invFreq) => pos.mul(invFreq),
    });
    const pb = positionBiasKernel({ name: "ts_alibi_v1", body: (score, _head, dist) => score.sub(dist) });
    const sm = shapeMappedKernel({
      name: "ts_scale_v1",
      lastAxisScaleNum: 1,
      lastAxisScaleDen: 2,
      body: () => k.inputLastAxisAt(0, k.outputCoord(0)),
    });
    const norm = normKernel({
      name: "ts_norm_v1",
      numParams: 1,
      passes: [{ monoid: "SUM", mapExpr: k.inputVar(0).mul(k.inputVar(0)), finalizeExpr: k.inputVar(0).div(k.inputVar(1)) }],
      epilogue: k.inputVar(0).div(k.inputVar(1).add(k.scalarParam(0)).sqrt()).mul(k.inputVar(2)),
    });
    const loss = lossKernel({
      name: "ts_mse_v1",
      element: (pred, labels) => pred.sub(labels).pow(2.0),
    });

    const bundle = new Bundle("all-families", [loopOp, red, scan, halves, mm, conv, rot, pb, sm, norm, loss]);
    const parsed = JSON.parse(bundle.toJson()) as { ops: { name: string }[] };
    assert.equal(parsed.ops.length, 11);
  });

  it("detects buggy IR mismatched against the independent JS reference oracle", () => {
    const buggy = elementwiseKernel({
      name: "ts_buggy_sq_v1",
      numInputs: 1,
      dtypes: ["F32"],
      body: (x) => x.mul(x).add(99.0),
      referenceFn: (x: unknown) => Number(x) * Number(x) + 1.0,
    });
    const b = new Bundle("buggy-bundle", [buggy]);
    assert.throws(() => verifyBundleJs(b), /JS oracle vs emitted IR mismatch/);
  });

  it("evaluates special math ops (erf, erfc, lgamma, fma, select, rint) accurately", () => {
    const expr = k.fma(k.erf(k.inputVar(0)), k.const(2.0), k.lgamma(k.const(5.0)));
    const val = evalExprJson(expr.toJson(), [0.5], []);
    // erf(0.5) ~= 0.5204998778, lgamma(5) = ln(24) ~= 3.1780538303
    assert.ok(Math.abs(val - (2.0 * 0.5204998778 + Math.log(24.0))) < 1e-5);
  });

  it("emits valid example bundle with 7 ops and 36 verified golden test cases matching Java fixture", () => {
    assert.equal(EXAMPLE_BUNDLE.ops.length, 7);
    const cases = generateBundleTests(EXAMPLE_BUNDLE, { attachToBundle: false });
    assert.equal(cases.length, 36);

    const fixturePath = resolve(
      new URL("../../../platform-tests/src/test/resources/kernelspec/ts_dsl_bundle.json", import.meta.url).pathname,
    );
    if (existsSync(fixturePath)) {
      const fixture = JSON.parse(readFileSync(fixturePath, "utf-8")) as {
        bundleId: string;
        ops: unknown[];
        tests: unknown[];
      };
      assert.equal(fixture.bundleId, EXAMPLE_BUNDLE.bundleId);
      assert.equal(fixture.ops.length, EXAMPLE_BUNDLE.ops.length);
      assert.equal(fixture.tests.length, EXAMPLE_BUNDLE.tests.length);
    }
  });

  it("emits schemaVersion 2 per-backend tuning packs with hardware/shape matchers", () => {
    const pack = new Bundle("ts-tuning-pack-v1")
      .setCompatibility({ backends: ["cuda", "vulkan"], minDl4jVersion: "1.0.0" })
      .addTuning(
        tuningRule({
          id: "cuda-triton-fast",
          match: { backend: "triton", device: "*RTX*", computeCap: "sm_80+", op: "tanh", dtype: ["F32", "F16"] },
          lanes: ["triton", "nvrtc"],
          triton: { positionsPerProgram: 512, numWarps: 4, numStages: 3, tileK: 64 },
        }),
      )
      .addTuning(
        tuningRule({
          id: "vulkan-v3d-safe",
          match: { backend: "vulkan", vendorId: "0x14e4", maxSubgroupSize: 16, category: "CONVOLUTION" },
          vulkan: {
            preferredWorkgroupSize: 64,
            maxFusedOps: 3,
            maxFusedExprWeight: 5,
            vecWidth: 4,
            convTileTier: 0,
            convWPack: true,
          },
        }),
      );
    const obj = pack.toObject();
    assert.equal(obj.schemaVersion, 2);
    assert.equal(obj.ops, undefined);
    assert.equal(obj.compatibility?.minDl4jVersion, "1.0.0");
    assert.deepEqual(obj.compatibility?.backends, ["cuda", "vulkan"]);
    assert.equal(obj.tunings?.length, 2);
    assert.equal(obj.tunings?.[0].match?.computeCap, "sm_80+");
    assert.equal(obj.tunings?.[0].triton?.numWarps, 4);
    assert.equal(obj.tunings?.[1].match?.vendorId, "0x14e4");
    assert.equal(obj.tunings?.[1].vulkan?.convWPack, true);
  });

  it("emits schemaVersion 2 rewrite and runtime policy packs", () => {
    const pack = new Bundle("ts-rewrite-policy-pack")
      .addPolicy(
        policyRule({
          id: "deny-capture-op",
          match: { backend: "cuda", op: "tanh" },
          policy: { allowGraphCapture: false, forceComputePrecision: "F32", workspaceBudgetMB: 4 },
        }),
      )
      .addRewrite(
        rewriteRule({
          id: "fuse-swish",
          match: {
            backend: "*",
            dtypes: ["F32", "F16"],
            nodes: [
              { var: "s", op: "sigmoid", inputs: ["$x"] },
              { var: "m", ops: ["multiply", "mul"], inputs: ["$x", "s"] },
            ],
            root: "m",
          },
          replace: { op: "silu", inputs: ["$x"] },
        }),
      );
    const obj = pack.toObject();
    assert.equal(obj.schemaVersion, 2);
    assert.equal(obj.policies?.[0].policy?.allowGraphCapture, false);
    assert.equal(obj.rewrites?.[0].replace.op, "silu");
  });
});
