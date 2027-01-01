// Copyright (c) Eclipse Deeplearning4j
// SPDX-License-Identifier: Apache-2.0
// Independent JavaScript / TypeScript oracle verifier and golden test-vector generator
// for KernelSpec SideLoader JSON v1 bundles.

import { Bundle, evalExprJson } from "./builder.ts";
import type {
  GoldenTestCase,
  JsonScalarValue,
  KernelOpSpec,
  RowGraphJson,
  TensorJson,
} from "./types.ts";

// --- Deterministic PRNG (Mulberry32) for reproducible golden vectors ---

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randUniform(rng: () => number, lo: number, hi: number): number {
  return lo + rng() * (hi - lo);
}

// --- Dtype helpers & IEEE-754 half/bf16 quantization ---

export function isIntegralDtype(dtypeLabel: string): boolean {
  const u = dtypeLabel.toUpperCase();
  return (
    u === "I8" || u === "INT8" || u === "BYTE" ||
    u === "U8" || u === "UINT8" || u === "UBYTE" ||
    u === "I16" || u === "INT16" || u === "SHORT" ||
    u === "U16" || u === "UINT16" ||
    u === "I32" || u === "INT32" || u === "INT" ||
    u === "U32" || u === "UINT32" ||
    u === "I64" || u === "INT64" || u === "LONG" ||
    u === "U64" || u === "UINT64"
  );
}

export function isBoolDtype(dtypeLabel: string): boolean {
  const u = dtypeLabel.toUpperCase();
  return u === "BOOL" || u === "BOOLEAN";
}

function roundToF16(v: number): number {
  if (!Number.isFinite(v) || v === 0) return v;
  // Quantize to IEEE-754 binary16 precision (10-bit significand)
  const f32 = Math.fround(v);
  const buf = new ArrayBuffer(4);
  const fView = new Float32Array(buf);
  const uView = new Uint32Array(buf);
  fView[0] = f32;
  const bits = uView[0];
  const sign = (bits >>> 31) & 1;
  let exp = ((bits >>> 23) & 0xff) - 127;
  let mant = bits & 0x7fffff;
  if (exp > 15) return sign ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
  if (exp < -24) return sign ? -0.0 : 0.0;
  if (exp < -14) {
    const shift = -14 - exp;
    mant = (mant | 0x800000) >>> (shift + 13);
    const val = mant * Math.pow(2, -24);
    return sign ? -val : val;
  }
  const roundedMant = (mant + 0x1000) & 0x7fe000;
  if (roundedMant >= 0x800000) {
    exp += 1;
    mant = 0;
  } else {
    mant = roundedMant;
  }
  uView[0] = ((sign << 31) | ((exp + 127) << 23) | mant) >>> 0;
  return fView[0];
}

function roundToBf16(v: number): number {
  if (!Number.isFinite(v) || v === 0) return v;
  const buf = new ArrayBuffer(4);
  const fView = new Float32Array(buf);
  const uView = new Uint32Array(buf);
  fView[0] = Math.fround(v);
  const bits = uView[0];
  const lsb = (bits >>> 16) & 1;
  const rounded = (bits + 0x7fff + lsb) & 0xffff0000;
  uView[0] = rounded >>> 0;
  return fView[0];
}

export function castToDtype(v: number, dtypeLabel: string): number {
  const u = dtypeLabel.toUpperCase();
  if (isBoolDtype(u)) return v !== 0 ? 1 : 0;
  if (isIntegralDtype(u)) return Math.trunc(v);
  if (u === "F32" || u === "FLOAT" || u === "FLOAT32") return Math.fround(v);
  if (u === "F16" || u === "HALF" || u === "FLOAT16") return roundToF16(v);
  if (u === "BF16" || u === "BFLOAT16") return roundToBf16(v);
  return v;
}

export function defaultTolerances(dtypeLabel: string): [number, number] {
  const u = dtypeLabel.toUpperCase();
  if (u === "F64" || u === "DOUBLE" || u === "FLOAT64") return [1e-5, 1e-5];
  if (u === "F32" || u === "FLOAT" || u === "FLOAT32") return [1e-4, 1e-4];
  if (u === "F16" || u === "HALF" || u === "FLOAT16") return [5e-3, 5e-3];
  if (u === "BF16" || u === "BFLOAT16") return [2e-2, 2e-2];
  return [0.0, 0.0];
}

function encodeScalar(v: number | boolean, dtypeLabel: string): JsonScalarValue {
  if (isBoolDtype(dtypeLabel)) {
    return Boolean(v);
  }
  const n = Number(v);
  if (isIntegralDtype(dtypeLabel)) {
    return Math.trunc(n);
  }
  if (Number.isNaN(n)) return "NaN";
  if (!Number.isFinite(n)) return n > 0 ? "Infinity" : "-Infinity";
  return n;
}

export interface NdTensor {
  shape: number[];
  data: number[];
}

export function encodeTensor(tensor: NdTensor, dtypeLabel: string): TensorJson {
  return {
    shape: [...tensor.shape],
    dtype: dtypeLabel.toUpperCase(),
    data: tensor.data.map((x) => encodeScalar(x, dtypeLabel)),
  };
}

function numel(shape: readonly number[]): number {
  return shape.reduce((a, b) => a * b, 1);
}

function makeRandomTensor(
  shape: readonly number[],
  dtypeLabel: string,
  rng: () => number,
  lo = -2.0,
  hi = 2.0,
): NdTensor {
  const n = numel(shape);
  const data: number[] = new Array(n);
  for (let i = 0; i < n; i++) {
    if (isIntegralDtype(dtypeLabel)) {
      data[i] = Math.floor(randUniform(rng, -5, 6));
    } else if (isBoolDtype(dtypeLabel)) {
      data[i] = rng() >= 0.5 ? 1 : 0;
    } else {
      data[i] = castToDtype(randUniform(rng, lo, hi), dtypeLabel);
    }
  }
  return { shape: [...shape], data };
}

function broadcastShape(shapes: readonly (readonly number[])[]): number[] {
  const rank = Math.max(...shapes.map((s) => s.length));
  const out = new Array<number>(rank).fill(1);
  for (const s of shapes) {
    for (let i = 0; i < s.length; i++) {
      const dim = s[s.length - 1 - i];
      const pos = rank - 1 - i;
      if (out[pos] === 1) {
        out[pos] = dim;
      } else if (dim !== 1 && dim !== out[pos]) {
        throw new Error(`Incompatible broadcast shapes: ${JSON.stringify(shapes)}`);
      }
    }
  }
  return out;
}

function stridesOf(shape: readonly number[]): number[] {
  const st = new Array<number>(shape.length).fill(1);
  for (let i = shape.length - 2; i >= 0; i--) {
    st[i] = st[i + 1] * shape[i + 1];
  }
  return st;
}

function broadcastIndex(flatIdx: number, outShape: readonly number[], outStrides: readonly number[], inShape: readonly number[], inStrides: readonly number[]): number {
  const rankDiff = outShape.length - inShape.length;
  let rem = flatIdx;
  let inIdx = 0;
  for (let d = 0; d < outShape.length; d++) {
    const coord = Math.floor(rem / outStrides[d]);
    rem %= outStrides[d];
    const inAxis = d - rankDiff;
    if (inAxis >= 0 && inShape[inAxis] > 1) {
      inIdx += coord * inStrides[inAxis];
    }
  }
  return inIdx;
}

function approxEqual(expected: number, actual: number, atol: number, rtol: number): boolean {
  if (Number.isNaN(expected) && Number.isNaN(actual)) return true;
  if (Number.isNaN(expected) || Number.isNaN(actual)) return false;
  if (!Number.isFinite(expected) || !Number.isFinite(actual)) return expected === actual;
  return Math.abs(actual - expected) <= atol + rtol * Math.abs(expected);
}

// --- Independent JS evaluators for all KernelSpec op families ---

function evalElementwiseTensor(
  spec: KernelOpSpec,
  inputs: readonly NdTensor[],
  scalars: readonly number[],
  dtypeLabel: string,
): NdTensor {
  const outShape = broadcastShape(inputs.map((t) => t.shape));
  const outStrides = stridesOf(outShape);
  const inStrides = inputs.map((t) => stridesOf(t.shape));
  const n = numel(outShape);
  const outData = new Array<number>(n);

  for (let i = 0; i < n; i++) {
    const pt = inputs.map((t, k) => t.data[broadcastIndex(i, outShape, outStrides, t.shape, inStrides[k])]);
    const irVal = evalExprJson(spec.body!, pt, scalars);
    if (spec._jsFn) {
      const refVal = Number(spec._jsFn(...pt, ...scalars));
      if (!approxEqual(refVal, irVal, 1e-5, 1e-5)) {
        throw new Error(
          `JS oracle vs emitted IR mismatch for '${spec.name}' at ${JSON.stringify(pt)} (scalars=${JSON.stringify(scalars)}): ` +
            `js=${refVal} vs ir=${irVal}`,
        );
      }
    }
    outData[i] = castToDtype(irVal, dtypeLabel);
  }
  return { shape: outShape, data: outData };
}

function evalReductionTensor(
  spec: KernelOpSpec,
  input: NdTensor,
  axis: number | null,
  keepDims: boolean,
  scalars: readonly number[],
  dtypeLabel: string,
): NdTensor {
  const red = spec.reduction!;
  const fold1d = (vals: readonly number[]): number => {
    let acc = evalExprJson(red.init, [], scalars);
    for (const v of vals) {
      acc = evalExprJson(red.combine, [acc, v], scalars);
    }
    if (red.finalize) {
      acc = evalExprJson(red.finalize, [acc, vals.length], scalars);
    }
    return castToDtype(acc, dtypeLabel);
  };

  if (axis === null) {
    const val = fold1d(input.data);
    return {
      shape: keepDims ? input.shape.map(() => 1) : [],
      data: [val],
    };
  }

  const rank = input.shape.length;
  const ax = axis >= 0 ? axis : axis + rank;
  const outShape: number[] = [];
  for (let d = 0; d < rank; d++) {
    if (d === ax) {
      if (keepDims) outShape.push(1);
    } else {
      outShape.push(input.shape[d]);
    }
  }
  const inStrides = stridesOf(input.shape);
  const outerShape = input.shape.filter((_, d) => d !== ax);
  const outerN = numel(outerShape);
  const outerStrides = stridesOf(outerShape);
  const axisLen = input.shape[ax];
  const outData = new Array<number>(outerN);

  for (let oi = 0; oi < outerN; oi++) {
    // Decode outer coordinates
    let rem = oi;
    const coords = new Array<number>(rank).fill(0);
    let od = 0;
    for (let d = 0; d < rank; d++) {
      if (d === ax) continue;
      coords[d] = Math.floor(rem / outerStrides[od]);
      rem %= outerStrides[od];
      od++;
    }
    const slice = new Array<number>(axisLen);
    for (let k = 0; k < axisLen; k++) {
      coords[ax] = k;
      let flat = 0;
      for (let d = 0; d < rank; d++) flat += coords[d] * inStrides[d];
      slice[k] = input.data[flat];
    }
    outData[oi] = fold1d(slice);
  }
  return { shape: outShape, data: outData };
}

function evalScanTensor(
  spec: KernelOpSpec,
  input: NdTensor,
  axis: number,
  exclusive: boolean,
  reverse: boolean,
  dtypeLabel: string,
): NdTensor {
  const monoid = (spec.scanArgs!.monoid || "ADD").toUpperCase();
  const rank = input.shape.length;
  const ax = axis >= 0 ? axis : axis + rank;
  const inStrides = stridesOf(input.shape);
  const outData = new Array<number>(input.data.length).fill(0);
  const outerShape = input.shape.filter((_, d) => d !== ax);
  const outerN = numel(outerShape);
  const outerStrides = stridesOf(outerShape);
  const axisLen = input.shape[ax];

  const identityVal =
    monoid === "MUL" ? 1 :
    monoid === "MAX" ? Number.NEGATIVE_INFINITY :
    monoid === "MIN" ? Number.POSITIVE_INFINITY : 0;

  const combineVal = (a: number, b: number): number => {
    if (monoid === "MUL") return a * b;
    if (monoid === "MAX") return Math.max(a, b);
    if (monoid === "MIN") return Math.min(a, b);
    return a + b;
  };

  for (let oi = 0; oi < outerN; oi++) {
    let rem = oi;
    const coords = new Array<number>(rank).fill(0);
    let od = 0;
    for (let d = 0; d < rank; d++) {
      if (d === ax) continue;
      coords[d] = Math.floor(rem / outerStrides[od]);
      rem %= outerStrides[od];
      od++;
    }
    const flatIndices = new Array<number>(axisLen);
    for (let k = 0; k < axisLen; k++) {
      coords[ax] = k;
      let flat = 0;
      for (let d = 0; d < rank; d++) flat += coords[d] * inStrides[d];
      flatIndices[k] = flat;
    }
    let acc = identityVal;
    for (let step = 0; step < axisLen; step++) {
      const k = reverse ? axisLen - 1 - step : step;
      const idx = flatIndices[k];
      const v = input.data[idx];
      if (exclusive) {
        outData[idx] = castToDtype(acc, dtypeLabel);
        acc = combineVal(acc, v);
      } else {
        acc = combineVal(acc, v);
        outData[idx] = castToDtype(acc, dtypeLabel);
      }
    }
  }
  return { shape: [...input.shape], data: outData };
}

function evalNormTensor(
  spec: KernelOpSpec,
  inputs: readonly NdTensor[],
  scalars: readonly number[],
  dtypeLabel: string,
): NdTensor {
  const norm = spec.normAuthored!;
  const prog = norm.program;
  const x = inputs[0];
  const rows = x.shape[0];
  const cols = x.shape[1];
  const outData = new Array<number>(rows * cols);

  for (let r = 0; r < rows; r++) {
    const passStats: number[] = [];
    for (const p of prog.passes) {
      const kind = p.monoid.toUpperCase();
      let acc = kind === "MAX" ? Number.NEGATIVE_INFINITY : kind === "MIN" ? Number.POSITIVE_INFINITY : 0.0;
      for (let c = 0; c < cols; c++) {
        const xv = x.data[r * cols + c];
        const mapped = p.map ? evalExprJson(p.map, [xv, ...passStats], scalars) : xv;
        if (kind === "MAX") acc = Math.max(acc, mapped);
        else if (kind === "MIN") acc = Math.min(acc, mapped);
        else acc += mapped;
      }
      if (p.finalize) {
        acc = evalExprJson(p.finalize, [acc, cols], scalars);
      }
      passStats.push(acc);
    }
    for (let c = 0; c < cols; c++) {
      const xv = x.data[r * cols + c];
      const paramVals = inputs.slice(1).map((p) => p.data[c]);
      const y = evalExprJson(prog.epilogue, [xv, ...passStats, ...paramVals], scalars);
      outData[r * cols + c] = castToDtype(y, dtypeLabel);
    }
  }
  return { shape: [...x.shape], data: outData };
}

function evalLastAxisHalvesTensor(
  spec: KernelOpSpec,
  input: NdTensor,
  scalars: readonly number[],
  dtypeLabel: string,
): NdTensor {
  const rows = input.shape[0];
  const cols = input.shape[1];
  const half = cols / 2;
  const outData = new Array<number>(rows * half);

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < half; c++) {
      const a = input.data[r * cols + c];
      const b = input.data[r * cols + half + c];
      const irVal = evalExprJson(spec.lastAxisHalves!, [a, b], scalars);
      if (spec._jsFn) {
        const refVal = Number(spec._jsFn(a, b, ...scalars));
        if (!approxEqual(refVal, irVal, 1e-5, 1e-5)) {
          throw new Error(`LastAxisHalves JS oracle mismatch for '${spec.name}': js=${refVal} vs ir=${irVal}`);
        }
      }
      outData[r * half + c] = castToDtype(irVal, dtypeLabel);
    }
  }
  return { shape: [rows, half], data: outData };
}

function matmul2d(a: NdTensor, b: NdTensor, transA = false, transB = false): NdTensor {
  const m = transA ? a.shape[1] : a.shape[0];
  const kA = transA ? a.shape[0] : a.shape[1];
  const kB = transB ? b.shape[1] : b.shape[0];
  const n = transB ? b.shape[0] : b.shape[1];
  if (kA !== kB) {
    throw new Error(`Matmul inner dimension mismatch: ${kA} vs ${kB}`);
  }
  const out = new Array<number>(m * n).fill(0);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let sum = 0;
      for (let p = 0; p < kA; p++) {
        const av = transA ? a.data[p * a.shape[1] + i] : a.data[i * a.shape[1] + p];
        const bv = transB ? b.data[j * b.shape[1] + p] : b.data[p * b.shape[1] + j];
        sum += av * bv;
      }
      out[i * n + j] = sum;
    }
  }
  return { shape: [m, n], data: out };
}

function inferCompositeInputShapes(comp: RowGraphJson): number[][] {
  // Symbolic dimension unification for 2D matmul + elementwise RowGraphs (e.g. LoRA: [3,4], [4,5], [4,2], [2,5])
  const parent = new Map<string, string>();
  const find = (x: string): string => {
    if (!parent.has(x)) parent.set(x, x);
    let r = x;
    while (parent.get(r) !== r) r = parent.get(r)!;
    let c = x;
    while (c !== r) {
      const nxt = parent.get(c)!;
      parent.set(c, r);
      c = nxt;
    }
    return r;
  };
  const unite = (a: string, b: string): void => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent.set(rb, ra);
  };

  const inputDims: [string, string][] = Array.from({ length: comp.realInputs }, (_, i) => [
    `in_${i}_0`,
    `in_${i}_1`,
  ]);
  const nodeDims: [string, string][] = [];

  const dimsOf = (ref: { input?: number; node?: number }): [string, string] => {
    if (ref.input !== undefined) return inputDims[ref.input];
    return nodeDims[ref.node!];
  };

  for (const node of comp.nodes) {
    if (node.row === "matmul") {
      const a = dimsOf(node.operands[0]);
      const b = dimsOf(node.operands[1]);
      const tA = (node.iArgs?.[0] ?? 0) !== 0;
      const tB = (node.iArgs?.[1] ?? 0) !== 0;
      const aRow = tA ? a[1] : a[0];
      const aCol = tA ? a[0] : a[1];
      const bRow = tB ? b[1] : b[0];
      const bCol = tB ? b[0] : b[1];
      unite(aCol, bRow);
      nodeDims.push([aRow, bCol]);
    } else if (node.operands.length === 2) {
      const a = dimsOf(node.operands[0]);
      const b = dimsOf(node.operands[1]);
      unite(a[0], b[0]);
      unite(a[1], b[1]);
      nodeDims.push([a[0], a[1]]);
    } else {
      const a = dimsOf(node.operands[0]);
      nodeDims.push([a[0], a[1]]);
    }
  }

  const rootSizes = new Map<string, number>();
  const palette = [3, 4, 5, 2, 6, 7];
  let pIdx = 0;
  const sizeOf = (sym: string): number => {
    const r = find(sym);
    if (!rootSizes.has(r)) {
      rootSizes.set(r, palette[pIdx % palette.length]);
      pIdx++;
    }
    return rootSizes.get(r)!;
  };
  return inputDims.map(([r, c]) => [sizeOf(r), sizeOf(c)]);
}

function evalCompositeTensor(
  comp: RowGraphJson,
  inputs: readonly NdTensor[],
  tArgs: readonly number[],
  dtypeLabel: string,
): NdTensor[] {
  const nodeResults: NdTensor[] = [];
  const outputs = new Array<NdTensor>(comp.realOutputs);

  const getOperand = (ref: { input?: number; node?: number }): NdTensor => {
    if (ref.input !== undefined) return inputs[ref.input];
    return nodeResults[ref.node!];
  };

  const resolveTArg = (entry: number | { parentTArg?: number; default?: number; const?: number }): number => {
    if (typeof entry === "number") return entry;
    if (entry.parentTArg !== undefined) {
      return entry.parentTArg < tArgs.length ? tArgs[entry.parentTArg] : (entry.default ?? 0.0);
    }
    return entry.const ?? entry.default ?? 0.0;
  };

  for (const node of comp.nodes) {
    let res: NdTensor;
    if (node.row === "matmul") {
      const a = getOperand(node.operands[0]);
      const b = getOperand(node.operands[1]);
      const tA = (node.iArgs?.[0] ?? 0) !== 0;
      const tB = (node.iArgs?.[1] ?? 0) !== 0;
      res = matmul2d(a, b, tA, tB);
    } else if (node.row === "add" || node.row === "subtract" || node.row === "multiply" || node.row === "divide") {
      const a = getOperand(node.operands[0]);
      const b = getOperand(node.operands[1]);
      const data = a.data.map((av, idx) => {
        const bv = b.data[idx];
        if (node.row === "add") return av + bv;
        if (node.row === "subtract") return av - bv;
        if (node.row === "multiply") return av * bv;
        return av / bv;
      });
      res = { shape: [...a.shape], data };
    } else if (
      node.row === "add_scalar" ||
      node.row === "sub_scalar" ||
      node.row === "mul_scalar" ||
      node.row === "div_scalar"
    ) {
      const a = getOperand(node.operands[0]);
      const s = resolveTArg(node.tArgs![0]);
      const data = a.data.map((av) => {
        if (node.row === "add_scalar") return av + s;
        if (node.row === "sub_scalar") return av - s;
        if (node.row === "mul_scalar") return av * s;
        return av / s;
      });
      res = { shape: [...a.shape], data };
    } else if (node.row === "neg") {
      const a = getOperand(node.operands[0]);
      res = { shape: [...a.shape], data: a.data.map((v) => -v) };
    } else {
      throw new Error(`Composite oracle does not support RowGraph node row '${node.row}'`);
    }

    res = { shape: res.shape, data: res.data.map((v) => castToDtype(v, dtypeLabel)) };
    nodeResults.push(res);
    if (node.result.output !== undefined) {
      outputs[node.result.output] = res;
    }
  }
  return outputs;
}

// --- Public golden test generator ---

export function generateTestsForOp(spec: KernelOpSpec, seed = 20261225): GoldenTestCase[] {
  const rng = createRng(seed);
  const cases: GoldenTestCase[] = [];
  const dtypes = spec.dtypes.length > 0 ? spec.dtypes : ["F32"];
  const defaultScalars = (spec.scalars ?? []).map((s) => Number(s.default));

  // 1. Elementwise
  if (spec.body && !spec.matmulArgs && !spec.convolutionExpansion && spec.category !== "SHAPE_MAPPED_ELEMENTWISE") {
    for (const dt of dtypes) {
      const [atol, rtol] = defaultTolerances(dt);
      const scalarVariants: { suffix: string; tArgs: number[]; resolved: number[] }[] = [
        { suffix: "s0", tArgs: [], resolved: defaultScalars },
      ];
      if (defaultScalars.length > 0) {
        const alt = defaultScalars.map((v) => v + 0.5);
        scalarVariants.push({ suffix: "s1", tArgs: alt, resolved: alt });
      }
      for (const sv of scalarVariants) {
        const inputs = Array.from({ length: spec.numInputs }, () =>
          makeRandomTensor([3, 5], dt, rng, -2.0, 2.0),
        );
        const expected = evalElementwiseTensor(spec, inputs, sv.resolved, dt);
        cases.push({
          op: spec.name,
          name: `rect2d_${dt}_${sv.suffix}`,
          dtype: dt,
          inputs: inputs.map((t) => encodeTensor(t, dt)),
          tArgs: sv.tArgs,
          iArgs: [],
          bArgs: [],
          expectedOutputs: [encodeTensor(expected, dt)],
          atol,
          rtol,
          checkLayouts: true,
          checkSameDiff: true,
        });
      }
      // Edge values for 1-input floating elementwise ops
      if (spec.numInputs === 1 && !isIntegralDtype(dt) && !isBoolDtype(dt)) {
        const edgeRaw = [-3.5, -1.0, -0.0, 0.0, 0.25, 1.5, 4.0, Number.NaN];
        const edgeTensor: NdTensor = { shape: [edgeRaw.length], data: edgeRaw.map((v) => castToDtype(v, dt)) };
        const expected = evalElementwiseTensor(spec, [edgeTensor], defaultScalars, dt);
        cases.push({
          op: spec.name,
          name: `edge_values_${dt}`,
          dtype: dt,
          inputs: [encodeTensor(edgeTensor, dt)],
          tArgs: [],
          iArgs: [],
          bArgs: [],
          expectedOutputs: [encodeTensor(expected, dt)],
          atol,
          rtol,
          checkLayouts: true,
          checkSameDiff: true,
        });
      }
    }
    return cases;
  }

  // 2. Reduction
  if (spec.reduction) {
    for (const dt of dtypes) {
      const [atol, rtol] = defaultTolerances(dt);
      const x = makeRandomTensor([3, 4], dt, rng, -2.0, 2.0);
      const configs: { name: string; axis: number | null; keepDims: boolean; iArgs: number[]; bArgs: boolean[] }[] = [
        { name: `whole_${dt}`, axis: null, keepDims: false, iArgs: [], bArgs: [false] },
        { name: `axis1_kd0_${dt}`, axis: 1, keepDims: false, iArgs: [1], bArgs: [false] },
        { name: `axis0_kd1_${dt}`, axis: 0, keepDims: true, iArgs: [0], bArgs: [true] },
      ];
      for (const cfg of configs) {
        const expected = evalReductionTensor(spec, x, cfg.axis, cfg.keepDims, defaultScalars, dt);
        cases.push({
          op: spec.name,
          name: cfg.name,
          dtype: dt,
          inputs: [encodeTensor(x, dt)],
          tArgs: [],
          iArgs: cfg.iArgs,
          bArgs: cfg.bArgs,
          expectedOutputs: [encodeTensor(expected, dt)],
          atol,
          rtol,
          checkLayouts: true,
          checkSameDiff: true,
        });
      }
    }
    return cases;
  }

  // 3. Cumulative scan (ScanContract ABI: iArgs = [exclusive(0/1), reverse(0/1), axis])
  if (spec.scanArgs) {
    for (const dt of dtypes) {
      const [atol, rtol] = defaultTolerances(dt);
      const x = makeRandomTensor([3, 5], dt, rng, -2.0, 2.0);
      for (const ax of [1, 0]) {
        const expected = evalScanTensor(spec, x, ax, false, false, dt);
        cases.push({
          op: spec.name,
          name: `scan_axis${ax}_${dt}`,
          dtype: dt,
          inputs: [encodeTensor(x, dt)],
          tArgs: [],
          iArgs: [0, 0, ax],
          bArgs: [],
          expectedOutputs: [encodeTensor(expected, dt)],
          atol,
          rtol,
          checkLayouts: true,
          checkSameDiff: true,
        });
      }
    }
    return cases;
  }

  // 4. Authored normalization
  if (spec.normAuthored) {
    const epsScalars = spec.normAuthored.readsEpsilon ? [spec.normAuthored.epsilonDefault] : [];
    for (const dt of dtypes) {
      const [atol, rtol] = defaultTolerances(dt);
      const x = makeRandomTensor([3, 6], dt, rng, -2.0, 2.0);
      const params = Array.from({ length: spec.normAuthored.numParams }, () =>
        makeRandomTensor([6], dt, rng, 0.5, 1.5),
      );
      const inputs = [x, ...params];
      const expected = evalNormTensor(spec, inputs, epsScalars, dt);
      cases.push({
        op: spec.name,
        name: `norm_${dt}`,
        dtype: dt,
        inputs: inputs.map((t) => encodeTensor(t, dt)),
        tArgs: epsScalars,
        iArgs: [],
        bArgs: [],
        expectedOutputs: [encodeTensor(expected, dt)],
        atol,
        rtol,
        checkLayouts: true,
        checkSameDiff: true,
      });
    }
    return cases;
  }

  // 5. Last-axis halves
  if (spec.lastAxisHalves) {
    for (const dt of dtypes) {
      const [atol, rtol] = defaultTolerances(dt);
      const x = makeRandomTensor([3, 8], dt, rng, -2.0, 2.0);
      const expected = evalLastAxisHalvesTensor(spec, x, defaultScalars, dt);
      cases.push({
        op: spec.name,
        name: `halves_${dt}`,
        dtype: dt,
        inputs: [encodeTensor(x, dt)],
        tArgs: [],
        iArgs: [],
        bArgs: [],
        expectedOutputs: [encodeTensor(expected, dt)],
        atol,
        rtol,
        checkLayouts: true,
        checkSameDiff: true,
      });
    }
    return cases;
  }

  // 6. RowGraph composite
  if (spec.composite) {
    const shapes = inferCompositeInputShapes(spec.composite);
    const metaScalars = (spec._meta?.["scalarDefaults"] as number[] | undefined) ?? [];
    for (const dt of dtypes) {
      const [atol, rtol] = defaultTolerances(dt);
      const variants: { suffix: string; tArgs: number[] }[] = [{ suffix: "s0", tArgs: [] }];
      if (metaScalars.length > 0) {
        variants.push({ suffix: "s1", tArgs: metaScalars.map((v) => v + 0.25) });
      }
      for (const v of variants) {
        const inputs = shapes.map((sh) => makeRandomTensor(sh, dt, rng, -1.5, 1.5));
        const expected = evalCompositeTensor(spec.composite, inputs, v.tArgs, dt);
        cases.push({
          op: spec.name,
          name: `composite_${dt}_${v.suffix}`,
          dtype: dt,
          inputs: inputs.map((t) => encodeTensor(t, dt)),
          tArgs: v.tArgs,
          iArgs: [],
          bArgs: [],
          expectedOutputs: expected.map((t) => encodeTensor(t, dt)),
          atol,
          rtol,
          checkLayouts: true,
          checkSameDiff: true,
        });
      }
    }
    return cases;
  }

  return cases;
}

export function generateBundleTests(
  bundle: Bundle,
  options: { attachToBundle?: boolean; seed?: number } = {},
): GoldenTestCase[] {
  const attach = options.attachToBundle ?? true;
  const baseSeed = options.seed ?? 20261225;
  const allCases: GoldenTestCase[] = [];
  for (let i = 0; i < bundle.ops.length; i++) {
    const opCases = generateTestsForOp(bundle.ops[i], baseSeed + i * 97);
    allCases.push(...opCases);
  }
  if (attach) {
    bundle.tests.length = 0;
    bundle.tests.push(...allCases);
  }
  return allCases;
}

export function verifyBundleJs(bundle: Bundle): GoldenTestCase[] {
  return generateBundleTests(bundle, { attachToBundle: false });
}
