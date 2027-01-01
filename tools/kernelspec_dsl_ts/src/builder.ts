// Copyright (c) Eclipse Deeplearning4j
// SPDX-License-Identifier: Apache-2.0
// High-level KernelSpec builders, RowGraph tracer, Expr evaluator, and JSON Bundle emitter.

import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import {
  Expr,
  coerceExpr,
  constVal,
  inputVar,
  scalarParam,
  storageRound,
  type ExprLike,
} from "./expr.ts";
import type {
  ExprGraphJson,
  GoldenTestCase,
  KernelBundleJson,
  KernelCategory,
  KernelDtype,
  KernelOpSpec,
  KernelRewriteRuleJson,
  KernelTuningRuleJson,
  NormPassJson,
  OverrideMode,
  RowGraphJson,
  RowGraphNodeJson,
  RowGraphRefJson,
  RowGraphTArgJson,
  ScalarSpecJson,
  ShapeRule,
} from "./types.ts";

export interface ScalarSpec {
  name: string;
  tArgIndex: number;
  defaultValue: number;
  required?: boolean;
}

export function scalarSpecToJson(s: ScalarSpec): ScalarSpecJson {
  return {
    name: s.name,
    tArgIndex: Math.trunc(s.tArgIndex),
    default: Number(s.defaultValue),
    required: Boolean(s.required ?? false),
  };
}

export interface NormPassInput {
  monoid?: "SUM" | "MAX" | "MIN" | string;
  /** Alias for `monoid` */
  kind?: "SUM" | "MAX" | "MIN" | string;
  mapExpr?: ExprLike;
  finalizeExpr?: ExprLike;
}

function normPassToJson(p: NormPassInput): NormPassJson {
  const out: NormPassJson = { monoid: (p.monoid ?? p.kind ?? "SUM").toUpperCase() };
  if (p.mapExpr !== undefined) {
    out.map = coerceExpr(p.mapExpr).toJson();
  }
  if (p.finalizeExpr !== undefined) {
    out.finalize = coerceExpr(p.finalizeExpr).toJson();
  }
  return out;
}

function normalizeOverride(override?: OverrideMode): OverrideMode | undefined {
  if (override === undefined || override === false) {
    return undefined;
  }
  if (override === true || override === "math" || override === "full") {
    return override;
  }
  throw new Error(`Invalid override mode '${String(override)}' (expected boolean | "math" | "full")`);
}

function inferElementwiseCategory(numInputs: number): KernelCategory {
  if (numInputs <= 1) return "UNARY_ELEMENTWISE";
  if (numInputs === 2) return "BINARY_ELEMENTWISE";
  return "TERNARY_ELEMENTWISE";
}

export interface ElementwiseKernelOptions {
  name: string;
  numInputs: number;
  scalars?: readonly ScalarSpec[];
  category?: KernelCategory | string;
  dtypes?: readonly (KernelDtype | string)[];
  shapeRule?: ShapeRule | string;
  override?: OverrideMode;
  referenceFn?: (...args: unknown[]) => unknown;
  body: (...args: Expr[]) => ExprLike;
}

export function elementwiseKernel(opts: ElementwiseKernelOptions): KernelOpSpec {
  const scalars = opts.scalars ?? [];
  const exprArgs: Expr[] = [];
  for (let i = 0; i < opts.numInputs; i++) {
    exprArgs.push(inputVar(i));
  }
  for (let i = 0; i < scalars.length; i++) {
    exprArgs.push(storageRound(scalarParam(scalars[i].tArgIndex)));
  }
  const root = coerceExpr(opts.body(...exprArgs));
  const op: KernelOpSpec = {
    name: opts.name,
    category: opts.category ?? inferElementwiseCategory(opts.numInputs),
    numInputs: opts.numInputs,
    dtypes: [...(opts.dtypes ?? ["F32", "F64"])],
    body: root.toJson(),
  };
  if (scalars.length > 0) {
    op.scalars = scalars.map(scalarSpecToJson);
  }
  if (opts.shapeRule !== undefined) {
    op.shapeRule = opts.shapeRule;
  } else if (opts.numInputs > 1) {
    op.shapeRule = "BROADCAST_INPUTS";
  }
  const ov = normalizeOverride(opts.override);
  if (ov !== undefined) {
    op.override = ov;
  }
  if (opts.referenceFn !== undefined) {
    op._jsFn = opts.referenceFn;
  }
  return op;
}

export interface ReductionKernelOptions {
  name: string;
  init: ExprLike;
  combine: (acc: Expr, x: Expr, ...scalars: Expr[]) => ExprLike;
  finalize?: (acc: Expr, count: Expr, ...scalars: Expr[]) => ExprLike;
  identity?: string;
  reduceBlock?: string;
  scalars?: readonly ScalarSpec[];
  category?: KernelCategory | string;
  dtypes?: readonly (KernelDtype | string)[];
  override?: OverrideMode;
  referenceFn?: (...args: unknown[]) => unknown;
}

export function reductionKernel(opts: ReductionKernelOptions): KernelOpSpec {
  const scalars = opts.scalars ?? [];
  const sParams = scalars.map((s) => storageRound(scalarParam(s.tArgIndex)));
  const initJson = coerceExpr(opts.init).toJson();
  const combineJson = coerceExpr(opts.combine(inputVar(0), inputVar(1), ...sParams)).toJson();
  const reduction: KernelOpSpec["reduction"] = {
    init: initJson,
    combine: combineJson,
  };
  if (opts.finalize !== undefined) {
    reduction.finalize = coerceExpr(opts.finalize(inputVar(0), inputVar(1), ...sParams)).toJson();
  }
  if (opts.identity !== undefined) {
    reduction.identity = opts.identity;
  }
  if (opts.reduceBlock !== undefined) {
    reduction.reduceBlock = opts.reduceBlock;
  }
  const op: KernelOpSpec = {
    name: opts.name,
    category: opts.category ?? "REDUCTION",
    numInputs: 1,
    dtypes: [...(opts.dtypes ?? ["F32", "F64"])],
    shapeRule: "REDUCE",
    reduction,
  };
  if (scalars.length > 0) {
    op.scalars = scalars.map(scalarSpecToJson);
  }
  const ov = normalizeOverride(opts.override);
  if (ov !== undefined) {
    op.override = ov;
  }
  if (opts.referenceFn !== undefined) {
    op._jsFn = opts.referenceFn;
  }
  return op;
}

export interface ScanKernelOptions {
  name: string;
  monoid?: "ADD" | "MUL" | "MAX" | "MIN" | string;
  dataInput?: number;
  negateReverse?: boolean;
  dtypes?: readonly (KernelDtype | string)[];
  override?: OverrideMode;
  referenceFn?: (...args: unknown[]) => unknown;
}

export function scanKernel(opts: ScanKernelOptions): KernelOpSpec {
  const op: KernelOpSpec = {
    name: opts.name,
    category: "SCAN",
    numInputs: 1,
    dtypes: [...(opts.dtypes ?? ["F32", "F64", "I32", "I64"])],
    shapeRule: "SAME_AS_INPUT0",
    scanArgs: {
      monoid: (opts.monoid ?? "ADD").toUpperCase(),
      dataOperandIndex: Math.trunc(opts.dataInput ?? 0),
      negateReverse: Boolean(opts.negateReverse ?? false),
    },
  };
  const ov = normalizeOverride(opts.override);
  if (ov !== undefined) {
    op.override = ov;
  }
  if (opts.referenceFn !== undefined) {
    op._jsFn = opts.referenceFn;
  }
  return op;
}

export interface LastAxisHalvesKernelOptions {
  name: string;
  scalars?: readonly ScalarSpec[];
  dtypes?: readonly (KernelDtype | string)[];
  category?: KernelCategory | string;
  override?: OverrideMode;
  referenceFn?: (...args: unknown[]) => unknown;
  body: (firstHalf: Expr, secondHalf: Expr, ...scalars: Expr[]) => ExprLike;
}

export function lastAxisHalvesKernel(opts: LastAxisHalvesKernelOptions): KernelOpSpec {
  const scalars = opts.scalars ?? [];
  const sParams = scalars.map((s) => storageRound(scalarParam(s.tArgIndex)));
  const expr = coerceExpr(opts.body(inputVar(0), inputVar(1), ...sParams));
  const op: KernelOpSpec = {
    name: opts.name,
    category: opts.category ?? "FUSED_LLM",
    numInputs: 1,
    dtypes: [...(opts.dtypes ?? ["F32", "F64"])],
    shapeRule: "LAST_AXIS_HALVES",
    lastAxisHalves: expr.toJson(),
  };
  if (scalars.length > 0) {
    op.scalars = scalars.map(scalarSpecToJson);
  }
  const ov = normalizeOverride(opts.override);
  if (ov !== undefined) {
    op.override = ov;
  }
  if (opts.referenceFn !== undefined) {
    op._jsFn = opts.referenceFn;
  }
  return op;
}

export interface MatmulEpilogueKernelOptions {
  name: string;
  biasInput?: number;
  optionalBias?: boolean;
  dtypes?: readonly (KernelDtype | string)[];
  override?: OverrideMode;
  body: (acc: Expr, bias?: Expr) => ExprLike;
  referenceFn?: (...args: unknown[]) => unknown;
}

export function matmulEpilogueKernel(opts: MatmulEpilogueKernelOptions): KernelOpSpec {
  const biasInput = opts.biasInput ?? -1;
  const numInputs = biasInput >= 0 ? 3 : 2;
  const expr = coerceExpr(biasInput >= 0 ? opts.body(inputVar(0), inputVar(1)) : opts.body(inputVar(0)));
  const op: KernelOpSpec = {
    name: opts.name,
    category: "MATMUL",
    numInputs,
    dtypes: [...(opts.dtypes ?? ["F32", "F16", "BF16", "F64"])],
    shapeRule: "MATMUL",
    matmulExpansion: "GEMM",
    matmulEpilogue: expr.toJson(),
  };
  if (biasInput >= 0) {
    op.matmulArgs = {
      biasInput: Math.trunc(biasInput),
      optionalBias: Boolean(opts.optionalBias ?? false),
    };
  }
  const ov = normalizeOverride(opts.override);
  if (ov !== undefined) {
    op.override = ov;
  }
  if (opts.referenceFn !== undefined) {
    op._jsFn = opts.referenceFn;
  }
  return op;
}

export interface ConvEpilogueKernelOptions {
  name: string;
  expansion?: string;
  spatialRank?: number;
  causal?: boolean;
  numInputs?: number;
  dtypes?: readonly (KernelDtype | string)[];
  override?: OverrideMode;
  body: (acc: Expr) => ExprLike;
}

export function convEpilogueKernel(opts: ConvEpilogueKernelOptions): KernelOpSpec {
  const op: KernelOpSpec = {
    name: opts.name,
    category: "CONVOLUTION",
    numInputs: Math.trunc(opts.numInputs ?? 3),
    dtypes: [...(opts.dtypes ?? ["F32", "F16", "BF16", "F64"])],
    convolutionExpansion: (opts.expansion ?? "CONV2D").toUpperCase(),
    convolutionSpatialRank: Math.trunc(opts.spatialRank ?? 0),
    convolutionCausal: Boolean(opts.causal ?? false),
    convolutionEpilogue: coerceExpr(opts.body(inputVar(0))).toJson(),
  };
  const ov = normalizeOverride(opts.override);
  if (ov !== undefined) {
    op.override = ov;
  }
  return op;
}

export interface RotationKernelOptions {
  name: string;
  elementFn: (...args: Expr[]) => ExprLike;
  angleFn: (...args: Expr[]) => ExprLike;
  elementArity?: number;
  angleArity?: number;
  dataInput?: number;
  positionInput?: number;
  numInputs?: number;
  dtypes?: readonly (KernelDtype | string)[];
  override?: OverrideMode;
  referenceFn?: (...args: unknown[]) => unknown;
}

export function rotationKernel(opts: RotationKernelOptions): KernelOpSpec {
  const elN = opts.elementArity ?? Math.max(1, opts.elementFn.length);
  const anN = opts.angleArity ?? Math.max(1, opts.angleFn.length);
  const op: KernelOpSpec = {
    name: opts.name,
    category: "ROPE",
    numInputs: Math.trunc(opts.numInputs ?? 2),
    dtypes: [...(opts.dtypes ?? ["F32", "F16", "BF16", "F64"])],
    shapeRule: "SAME_AS_INPUT0",
    rotaryArgs: {
      dataInput: Math.trunc(opts.dataInput ?? 0),
      positionInput: Math.trunc(opts.positionInput ?? 1),
    },
    rotationPrograms: {
      element: coerceExpr(opts.elementFn(...Array.from({ length: elN }, (_, i) => inputVar(i)))).toJson(),
      angle: coerceExpr(opts.angleFn(...Array.from({ length: anN }, (_, i) => inputVar(i)))).toJson(),
    },
  };
  const ov = normalizeOverride(opts.override);
  if (ov !== undefined) {
    op.override = ov;
  }
  if (opts.referenceFn !== undefined) {
    op._jsFn = opts.referenceFn;
  }
  return op;
}

export interface PositionBiasKernelOptions {
  name: string;
  dtypes?: readonly (KernelDtype | string)[];
  override?: OverrideMode;
  body: (score: Expr, head: Expr, distance: Expr, heads: Expr) => ExprLike;
  referenceFn?: (...args: unknown[]) => unknown;
}

export function positionBiasKernel(opts: PositionBiasKernelOptions): KernelOpSpec {
  const op: KernelOpSpec = {
    name: opts.name,
    category: "FUSED_ATTENTION",
    numInputs: 1,
    dtypes: [...(opts.dtypes ?? ["F32", "F16", "BF16", "F64"])],
    shapeRule: "SAME_AS_INPUT0",
    positionBias: coerceExpr(opts.body(inputVar(0), inputVar(1), inputVar(2), scalarParam(0))).toJson(),
  };
  const ov = normalizeOverride(opts.override);
  if (ov !== undefined) {
    op.override = ov;
  }
  if (opts.referenceFn !== undefined) {
    op._jsFn = opts.referenceFn;
  }
  return op;
}

export interface ShapeMappedKernelOptions {
  name: string;
  numInputs?: number;
  lastAxisScaleNum?: number;
  lastAxisScaleDen?: number;
  lastAxisOffset?: number;
  dtypes?: readonly (KernelDtype | string)[];
  override?: OverrideMode;
  body: () => ExprLike;
  referenceFn?: (...args: unknown[]) => unknown;
}

export function shapeMappedKernel(opts: ShapeMappedKernelOptions): KernelOpSpec {
  const numInputs = Math.trunc(opts.numInputs ?? 1);
  const op: KernelOpSpec = {
    name: opts.name,
    category: "SHAPE_MAPPED_ELEMENTWISE",
    numInputs,
    dtypes: [...(opts.dtypes ?? ["F32", "F16", "BF16", "F64"])],
    shapeRule: "LAST_AXIS_SCALE",
    lastAxisScaleNum: Math.trunc(opts.lastAxisScaleNum ?? 1),
    lastAxisScaleDen: Math.trunc(opts.lastAxisScaleDen ?? 1),
    lastAxisOffset: Math.trunc(opts.lastAxisOffset ?? 0),
    alignments: Array.from({ length: numInputs }, () => "GATHERED"),
    body: coerceExpr(opts.body()).toJson(),
  };
  const ov = normalizeOverride(opts.override);
  if (ov !== undefined) {
    op.override = ov;
  }
  if (opts.referenceFn !== undefined) {
    op._jsFn = opts.referenceFn;
  }
  return op;
}

export interface NormKernelOptions {
  name: string;
  passes: readonly NormPassInput[];
  epilogue: ExprLike;
  prologue?: ExprLike;
  dataInput?: number;
  numParams?: number;
  axisIArg?: number;
  readsEpsilon?: boolean;
  epsilonDefault?: number;
  streams?: number;
  dtypes?: readonly (KernelDtype | string)[];
  override?: OverrideMode;
  referenceFn?: (...args: unknown[]) => unknown;
}

export function normKernel(opts: NormKernelOptions): KernelOpSpec {
  const numParams = Math.trunc(opts.numParams ?? 0);
  const program: NonNullable<KernelOpSpec["normAuthored"]>["program"] = {
    streams: Math.trunc(opts.streams ?? 1),
    passes: opts.passes.map(normPassToJson),
    epilogue: coerceExpr(opts.epilogue).toJson(),
  };
  if (opts.prologue !== undefined) {
    program.prologue = coerceExpr(opts.prologue).toJson();
  }
  const op: KernelOpSpec = {
    name: opts.name,
    category: "NORMALIZATION",
    numInputs: 1 + numParams,
    dtypes: [...(opts.dtypes ?? ["F32", "F16", "BF16", "F64"])],
    shapeRule: "SAME_AS_INPUT0",
    normAuthored: {
      dataInput: Math.trunc(opts.dataInput ?? 0),
      numParams,
      axisIArg: Math.trunc(opts.axisIArg ?? -1),
      readsEpsilon: Boolean(opts.readsEpsilon ?? true),
      epsilonDefault: Number(opts.epsilonDefault ?? 1e-6),
      program,
    },
  };
  const ov = normalizeOverride(opts.override);
  if (ov !== undefined) {
    op.override = ov;
  }
  if (opts.referenceFn !== undefined) {
    op._jsFn = opts.referenceFn;
  }
  return op;
}

export interface LossKernelOptions {
  name: string;
  element: (pred: Expr, labels: Expr) => ExprLike;
  dPred?: (pred: Expr, labels: Expr) => ExprLike;
  dLabels?: (pred: Expr, labels: Expr) => ExprLike;
  outputCount?: number;
  dtypes?: readonly (KernelDtype | string)[];
  override?: OverrideMode;
  referenceFn?: (...args: unknown[]) => unknown;
}

export function lossKernel(opts: LossKernelOptions): KernelOpSpec {
  const lra: NonNullable<KernelOpSpec["lossReductionAuthored"]> = {
    outputCount: Math.trunc(opts.outputCount ?? 1),
    element: coerceExpr(opts.element(inputVar(0), inputVar(1))).toJson(),
  };
  if (opts.dPred !== undefined) {
    lra.dElementDPred = coerceExpr(opts.dPred(inputVar(0), inputVar(1))).toJson();
  }
  if (opts.dLabels !== undefined) {
    lra.dElementDLabels = coerceExpr(opts.dLabels(inputVar(0), inputVar(1))).toJson();
  }
  const op: KernelOpSpec = {
    name: opts.name,
    category: "REDUCTION",
    numInputs: 3,
    dtypes: [...(opts.dtypes ?? ["F32", "F64"])],
    shapeRule: "LOSS_REDUCTION",
    lossReductionAuthored: lra,
  };
  const ov = normalizeOverride(opts.override);
  if (ov !== undefined) {
    op.override = ov;
  }
  if (opts.referenceFn !== undefined) {
    op._jsFn = opts.referenceFn;
  }
  return op;
}

// --- RowGraph composite tracer ---

export class RowTArg {
  readonly parentIndex?: number;
  readonly defaultValue: number;

  constructor(defaultValue: number, parentIndex?: number) {
    this.defaultValue = Number(defaultValue);
    this.parentIndex = parentIndex;
  }

  toJson(): RowGraphTArgJson {
    if (this.parentIndex !== undefined) {
      return { parentTArg: this.parentIndex, default: this.defaultValue };
    }
    return { const: this.defaultValue };
  }
}

export class RowTensor {
  readonly builder: RowGraphBuilder;
  readonly ref: RowGraphRefJson;

  constructor(builder: RowGraphBuilder, ref: RowGraphRefJson) {
    this.builder = builder;
    this.ref = ref;
  }

  matmul(other: RowTensor, options: { transposeA?: boolean; transposeB?: boolean } = {}): RowTensor {
    return this.builder.call("matmul", [this, other], {
      iArgs: [options.transposeA ? 1 : 0, options.transposeB ? 1 : 0],
    });
  }

  add(other: RowTensor | RowTArg | number): RowTensor {
    if (other instanceof RowTensor) {
      return this.builder.call("add", [this, other]);
    }
    const targ = other instanceof RowTArg ? other : new RowTArg(other);
    return this.builder.call("add_scalar", [this], { tArgs: [targ] });
  }

  sub(other: RowTensor | RowTArg | number): RowTensor {
    if (other instanceof RowTensor) {
      return this.builder.call("subtract", [this, other]);
    }
    const targ = other instanceof RowTArg ? other : new RowTArg(other);
    return this.builder.call("sub_scalar", [this], { tArgs: [targ] });
  }

  mul(other: RowTensor | RowTArg | number): RowTensor {
    if (other instanceof RowTensor) {
      return this.builder.call("multiply", [this, other]);
    }
    const targ = other instanceof RowTArg ? other : new RowTArg(other);
    return this.builder.call("mul_scalar", [this], { tArgs: [targ] });
  }

  div(other: RowTensor | RowTArg | number): RowTensor {
    if (other instanceof RowTensor) {
      return this.builder.call("divide", [this, other]);
    }
    const targ = other instanceof RowTArg ? other : new RowTArg(other);
    return this.builder.call("div_scalar", [this], { tArgs: [targ] });
  }

  neg(): RowTensor {
    return this.builder.call("neg", [this]);
  }

  transpose(perm?: readonly number[]): RowTensor {
    return this.builder.call("transpose", [this], { iArgs: perm ? [...perm] : [] });
  }

  reshape(shape: readonly number[]): RowTensor {
    return this.builder.call("reshape", [this], { iArgs: shape.map((d) => Math.trunc(d)) });
  }

  sum(axis?: number | readonly number[], keepdims = false): RowTensor {
    const ax = axis === undefined ? [] : Array.isArray(axis) ? axis.map((a) => Math.trunc(a)) : [Math.trunc(axis)];
    return this.builder.call("reduce_sum", [this], { iArgs: ax, bArgs: [keepdims] });
  }

  mean(axis?: number | readonly number[], keepdims = false): RowTensor {
    const ax = axis === undefined ? [] : Array.isArray(axis) ? axis.map((a) => Math.trunc(a)) : [Math.trunc(axis)];
    return this.builder.call("reduce_mean", [this], { iArgs: ax, bArgs: [keepdims] });
  }

  relu(): RowTensor { return this.builder.call("relu", [this], { tArgs: [0.0] }); }
  silu(): RowTensor { return this.builder.call("silu", [this]); }
  gelu(): RowTensor { return this.builder.call("gelu", [this]); }
  sigmoid(): RowTensor { return this.builder.call("sigmoid", [this]); }
  tanh(): RowTensor { return this.builder.call("tanh", [this]); }
  softmax(axis = -1): RowTensor { return this.builder.call("softmax", [this], { iArgs: [Math.trunc(axis)] }); }

  rmsNorm(gain: RowTensor, eps: number | RowTArg = 1e-6): RowTensor {
    return this.builder.call("rms_norm", [this, gain], { tArgs: [eps] });
  }

  layerNorm(gain: RowTensor, bias?: RowTensor, eps: number | RowTArg = 1e-5): RowTensor {
    const ops = bias ? [this, gain, bias] : [this, gain];
    return this.builder.call("layer_norm", ops, { tArgs: [eps] });
  }
}

export class RowGraphBuilder {
  readonly rank: number;
  readonly nodes: RowGraphNodeJson[] = [];

  constructor(rank = 2) {
    this.rank = Math.trunc(rank);
  }

  input(index: number): RowTensor {
    return new RowTensor(this, { input: Math.trunc(index) });
  }

  call(
    row: string,
    operands: readonly RowTensor[],
    args: {
      iArgs?: readonly number[];
      tArgs?: readonly (number | RowTArg | RowGraphTArgJson)[];
      bArgs?: readonly boolean[];
    } = {},
  ): RowTensor {
    const idx = this.nodes.length;
    const node: RowGraphNodeJson = {
      row,
      operands: operands.map((o) => ({ ...o.ref })),
      result: { node: idx },
    };
    if (args.iArgs && args.iArgs.length > 0) {
      node.iArgs = [...args.iArgs];
    }
    if (args.tArgs && args.tArgs.length > 0) {
      node.tArgs = args.tArgs.map((a) => (a instanceof RowTArg ? a.toJson() : a));
    }
    if (args.bArgs && args.bArgs.length > 0) {
      node.bArgs = [...args.bArgs];
    }
    this.nodes.push(node);
    return new RowTensor(this, { node: idx });
  }

  finish(outputs: readonly RowTensor[], realInputs: number): RowGraphJson {
    if (this.nodes.length === 0) {
      throw new Error("RowGraph has no nodes");
    }
    for (let outIdx = 0; outIdx < outputs.length; outIdx++) {
      const nodeIdx = outputs[outIdx].ref.node;
      if (nodeIdx === undefined) {
        throw new Error("RowGraph outputs must be produced by a node call");
      }
      this.nodes[nodeIdx].result = { output: outIdx };
    }
    return {
      rank: this.rank,
      realInputs,
      realOutputs: outputs.length,
      nodes: this.nodes,
    };
  }
}

export interface CompositeKernelOptions {
  name: string;
  numInputs: number;
  scalarDefaults?: readonly number[];
  rank?: number;
  category?: KernelCategory | string;
  dtypes?: readonly (KernelDtype | string)[];
  override?: OverrideMode;
  referenceFn?: (...args: unknown[]) => unknown;
  build: (g: RowGraphBuilder, inputs: RowTensor[], scalars: RowTArg[]) => RowTensor | RowTensor[];
}

export function compositeKernel(opts: CompositeKernelOptions): KernelOpSpec {
  const g = new RowGraphBuilder(opts.rank ?? 2);
  const inputs = Array.from({ length: opts.numInputs }, (_, i) => g.input(i));
  const scalars = (opts.scalarDefaults ?? []).map((d, i) => new RowTArg(d, i));
  const res = opts.build(g, inputs, scalars);
  const outs = Array.isArray(res) ? res : [res];
  const comp = g.finish(outs, opts.numInputs);
  const op: KernelOpSpec = {
    name: opts.name,
    category: opts.category ?? "MATMUL",
    numInputs: opts.numInputs,
    dtypes: [...(opts.dtypes ?? ["F32", "F64"])],
    shapeRule: "ROW_GRAPH_PROPAGATE",
    composite: comp,
  };
  const ov = normalizeOverride(opts.override);
  if (ov !== undefined) {
    op.override = ov;
  }
  if (opts.referenceFn !== undefined) {
    op._jsFn = opts.referenceFn;
  }
  return op;
}

// --- Pure-JS special math helpers for the ExprGraph evaluator ---

function erfJs(x: number): number {
  if (Number.isNaN(x)) return Number.NaN;
  if (!Number.isFinite(x)) return x > 0 ? 1.0 : -1.0;
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  // Abramowitz & Stegun 7.1.26 (max error 1.5e-7)
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const poly =
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return sign * (1.0 - poly * Math.exp(-ax * ax));
}

function lgammaJs(x: number): number {
  if (Number.isNaN(x)) return Number.NaN;
  if (x <= 0 && Math.floor(x) === x) return Number.POSITIVE_INFINITY;
  // Lanczos approximation (g=7, n=9)
  const p = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];
  if (x < 0.5) {
    return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgammaJs(1.0 - x);
  }
  const z = x - 1.0;
  let sum = p[0];
  for (let i = 1; i < p.length; i++) {
    sum += p[i] / (z + i);
  }
  const t = z + 7.5;
  return 0.5 * Math.log(2.0 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(sum);
}

function parseJsonNumber(v: unknown): number {
  if (typeof v === "number") return v;
  if (v === "NaN") return Number.NaN;
  if (v === "Infinity") return Number.POSITIVE_INFINITY;
  if (v === "-Infinity") return Number.NEGATIVE_INFINITY;
  return Number(v);
}

/** Pure-JS evaluator for serialized KernelSpec ExprGraph JSON v1 (supports CSE 'let' DAGs). */
export function evalExprJson(
  graph: ExprGraphJson | Record<string, unknown>,
  inputs: readonly number[],
  scalars: readonly number[] = [],
): number {
  const hasRootOrLet =
    typeof graph === "object" && graph !== null && ("root" in graph || "let" in graph);
  const lets = hasRootOrLet && graph.let ? (graph.let as Record<string, Record<string, unknown>>) : {};
  const root = hasRootOrLet && graph.root ? (graph.root as Record<string, unknown>) : (graph as Record<string, unknown>);
  const memo = new Map<string, number>();

  const ev = (node: unknown): number => {
    if (typeof node === "number") return node;
    const obj = node as Record<string, unknown>;
    if ("ref" in obj) {
      const k = String(obj["ref"]);
      if (!memo.has(k)) {
        memo.set(k, ev(lets[k]));
      }
      return memo.get(k)!;
    }
    if ("input" in obj) {
      return Number(inputs[Number(obj["input"])]);
    }
    if ("scalar" in obj) {
      return Number(scalars[Number(obj["scalar"])]);
    }
    if ("const" in obj) {
      return parseJsonNumber(obj["const"]);
    }
    const op = String(obj["op"]).toUpperCase();
    const rawArgs = (obj["args"] as unknown[]) ?? [];
    const a = rawArgs.map((arg) => ev(arg));

    switch (op) {
      case "STORAGE_ROUND":
      case "CONVERT":
      case "BITCAST":
        return a[0];
      case "NEG": return -a[0];
      case "ABS": return Math.abs(a[0]);
      case "EXP":
      case "FAST_EXP":
      case "FAST_EXP_APPROX":
        return Math.exp(a[0]);
      case "EXP_SCALED": return Math.exp(a[0] * a[1]);
      case "EXPM1": return Math.expm1(a[0]);
      case "LOG": return Math.log(a[0]);
      case "LOG1P": return Math.log1p(a[0]);
      case "LOG2": return Math.log2(a[0]);
      case "LOG10": return Math.log10(a[0]);
      case "SQRT":
      case "SQRT_SEED":
        return Math.sqrt(a[0]);
      case "TANH": return Math.tanh(a[0]);
      case "SIN": return Math.sin(a[0]);
      case "COS": return Math.cos(a[0]);
      case "TAN": return Math.tan(a[0]);
      case "SINH": return Math.sinh(a[0]);
      case "COSH": return Math.cosh(a[0]);
      case "ASIN": return Math.asin(a[0]);
      case "ACOS": return Math.acos(a[0]);
      case "ATAN": return Math.atan(a[0]);
      case "ASINH": return Math.asinh(a[0]);
      case "ACOSH": return Math.acosh(a[0]);
      case "ATANH": return Math.atanh(a[0]);
      case "FLOOR": return Math.floor(a[0]);
      case "CEIL": return Math.ceil(a[0]);
      case "TRUNC": return Math.trunc(a[0]);
      case "ROUND": return a[0] >= 0 ? Math.floor(a[0] + 0.5) : Math.ceil(a[0] - 0.5);
      case "RINT": {
        const f = Math.floor(a[0]);
        const frac = a[0] - f;
        if (frac > 0.5) return f + 1;
        if (frac < 0.5) return f;
        return f % 2 === 0 ? f : f + 1;
      }
      case "ERF": return erfJs(a[0]);
      case "ERFC": return 1.0 - erfJs(a[0]);
      case "LGAMMA": return lgammaJs(a[0]);
      case "TRUTH": return a[0] !== 0.0 ? 1.0 : 0.0;
      case "NOT": return a[0] !== 0.0 ? 0.0 : 1.0;
      case "BIT_AND": return (a[0] | 0) & (a[1] | 0);
      case "BIT_OR": return (a[0] | 0) | (a[1] | 0);
      case "BIT_XOR": return (a[0] | 0) ^ (a[1] | 0);
      case "BIT_NOT": return ~(a[0] | 0);
      case "SHL": return (a[0] | 0) << (a[1] | 0);
      case "SHR": return (a[0] | 0) >> (a[1] | 0);
      case "ADD": return a[0] + a[1];
      case "SUB": return a[0] - a[1];
      case "MUL": return a[0] * a[1];
      case "DIV": return a[0] / a[1];
      case "POW": return Math.pow(a[0], a[1]);
      case "MIN": return Number.isNaN(a[0]) ? a[0] : Number.isNaN(a[1]) ? a[1] : Math.min(a[0], a[1]);
      case "MAX": return Number.isNaN(a[0]) ? a[0] : Number.isNaN(a[1]) ? a[1] : Math.max(a[0], a[1]);
      case "ATAN2": return Math.atan2(a[0], a[1]);
      case "FMOD": return a[0] % a[1];
      case "REMAINDER": {
        const q = Math.round(a[0] / a[1]);
        return a[0] - q * a[1];
      }
      case "CMP_LT":
      case "LT":
        return a[0] < a[1] ? 1.0 : 0.0;
      case "CMP_LE":
      case "LE":
        return a[0] <= a[1] ? 1.0 : 0.0;
      case "CMP_GT":
      case "GT":
        return a[0] > a[1] ? 1.0 : 0.0;
      case "CMP_GE":
      case "GE":
        return a[0] >= a[1] ? 1.0 : 0.0;
      case "CMP_EQ":
      case "EQ":
        return a[0] === a[1] ? 1.0 : 0.0;
      case "CMP_NE":
      case "NE":
        return a[0] !== a[1] ? 1.0 : 0.0;
      case "AND": return a[0] !== 0.0 && a[1] !== 0.0 ? 1.0 : 0.0;
      case "OR": return a[0] !== 0.0 || a[1] !== 0.0 ? 1.0 : 0.0;
      case "SELECT": return a[0] !== 0.0 ? a[1] : a[2];
      case "FMA": return a[0] * a[1] + a[2];
      default:
        throw new Error(`evalExprJson does not support op '${op}'`);
    }
  };

  return ev(root);
}

// --- Per-backend KernelTuning rule builder ---

export function tuningRule(rule: KernelTuningRuleJson): KernelTuningRuleJson {
  if (!rule.id || rule.id.trim().length === 0) {
    throw new Error("tuningRule requires a non-empty 'id'");
  }
  return { ...rule };
}

export function policyRule(rule: KernelTuningRuleJson): KernelTuningRuleJson {
  return tuningRule(rule);
}

export function rewriteRule(rule: KernelRewriteRuleJson): KernelRewriteRuleJson {
  if (!rule.id || rule.id.trim().length === 0) {
    throw new Error("rewriteRule requires a non-empty 'id'");
  }
  return { ...rule };
}

// --- Bundle container ---

export class Bundle {
  readonly bundleId: string;
  readonly ops: KernelOpSpec[];
  readonly tunings: KernelTuningRuleJson[];
  readonly policies: KernelTuningRuleJson[];
  readonly rewrites: KernelRewriteRuleJson[];
  readonly schemaVersion: number;
  readonly tests: GoldenTestCase[];
  compatibility?: { backends?: string[]; minDl4jVersion?: string; maxDl4jVersion?: string };

  constructor(
    bundleId: string,
    ops: KernelOpSpec[] = [],
    schemaVersion = 1,
    tests: GoldenTestCase[] = [],
    tunings: KernelTuningRuleJson[] = [],
  ) {
    this.bundleId = bundleId;
    this.ops = [...ops];
    this.tunings = [...tunings];
    this.policies = [];
    this.rewrites = [];
    this.schemaVersion = schemaVersion;
    this.tests = [...tests];
  }

  add(opSpec: KernelOpSpec): this {
    this.ops.push(opSpec);
    return this;
  }

  addTuning(rule: KernelTuningRuleJson): this {
    this.tunings.push(tuningRule(rule));
    return this;
  }

  addPolicy(rule: KernelTuningRuleJson): this {
    this.policies.push(policyRule(rule));
    return this;
  }

  addRewrite(rule: KernelRewriteRuleJson): this {
    this.rewrites.push(rewriteRule(rule));
    return this;
  }

  setCompatibility(compat: { backends?: string[]; minDl4jVersion?: string; maxDl4jVersion?: string }): this {
    this.compatibility = { ...compat };
    return this;
  }

  toObject(): KernelBundleJson {
    const cleanedOps: KernelOpSpec[] = this.ops.map((op) => {
      const cleaned: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(op)) {
        if (!k.startsWith("_")) {
          cleaned[k] = v;
        }
      }
      return cleaned as unknown as KernelOpSpec;
    });
    const needsV2 =
      this.tunings.length > 0 ||
      this.policies.length > 0 ||
      this.rewrites.length > 0 ||
      this.compatibility !== undefined;
    const out: KernelBundleJson = {
      schemaVersion: needsV2 ? Math.max(2, this.schemaVersion) : this.schemaVersion,
      bundleId: this.bundleId,
    };
    if (this.compatibility !== undefined) {
      out.compatibility = { ...this.compatibility };
    }
    if (cleanedOps.length > 0) {
      out.ops = cleanedOps;
    }
    if (this.tunings.length > 0) {
      out.tunings = [...this.tunings];
    }
    if (this.policies.length > 0) {
      out.policies = [...this.policies];
    }
    if (this.rewrites.length > 0) {
      out.rewrites = [...this.rewrites];
    }
    if (this.tests.length > 0) {
      out.tests = [...this.tests];
    }
    return out;
  }

  toJson(indent = 2): string {
    return JSON.stringify(this.toObject(), null, indent);
  }

  save(filePath: string): string {
    const abs = resolve(filePath);
    mkdirSync(dirname(abs), { recursive: true });
    writeFileSync(abs, `${this.toJson()}\n`, "utf-8");
    return abs;
  }

  verifyElementwise(
    opName: string,
    sampleInputs: readonly (readonly number[])[],
    scalars: readonly number[] = [],
    atol = 1e-6,
  ): void {
    const spec = this.ops.find((o) => o.name === opName);
    if (!spec) {
      throw new Error(`Op '${opName}' not found in bundle '${this.bundleId}'`);
    }
    if (!spec._jsFn) {
      throw new Error(`Op '${opName}' has no JS reference function attached`);
    }
    if (!spec.body) {
      throw new Error(`Op '${opName}' is not an elementwise op with a 'body'`);
    }
    const resolvedScalars = [...scalars];
    for (const s of spec.scalars ?? []) {
      if (resolvedScalars.length <= s.tArgIndex) {
        resolvedScalars.push(Number(s.default));
      }
    }
    const n = sampleInputs[0].length;
    for (let i = 0; i < n; i++) {
      const pt = sampleInputs.map((col) => Number(col[i]));
      const expected = Number(spec._jsFn(...pt, ...resolvedScalars));
      const actual = evalExprJson(spec.body, pt, resolvedScalars);
      const bothNaN = Number.isNaN(expected) && Number.isNaN(actual);
      if (!bothNaN && Math.abs(expected - actual) > atol) {
        throw new Error(
          `Parity mismatch for '${opName}' at sample ${i} (${JSON.stringify(pt)}): ` +
            `js=${expected} vs emitted_ir=${actual} (atol=${atol})`,
        );
      }
    }
  }
}

export { constVal };
