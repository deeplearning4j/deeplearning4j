// Copyright (c) Eclipse Deeplearning4j
// SPDX-License-Identifier: Apache-2.0
// Immutable symbolic ExprGraph DSL with automatic CSE ('let' DAG hoisting)
// targeting libnd4j KernelSpec JSON v1.

import type { ExprGraphJson, ExprNodeJson, ExprOpName, KernelDtype } from "./types.ts";

export type ExprLike = Expr | number | boolean;

export type ExprKind =
  | "input"
  | "scalar"
  | "scalar_integral"
  | "const"
  | "position_word"
  | "output_coord"
  | "output_extent"
  | "reduce_position"
  | "loop_carried"
  | "input_shifted"
  | "input_extent"
  | "arg_param"
  | "convert"
  | "bitcast"
  | "input_last_axis_at"
  | "input_gather"
  | "bounded_loop"
  | "loop_result"
  | "op";

export interface ExprInit {
  op?: ExprOpName;
  args?: readonly Expr[];
  payload?: Record<string, unknown>;
  computeType?: KernelDtype | string;
  noContraction?: boolean;
}

let nextExprId = 1;

export function coerceExpr(value: ExprLike): Expr {
  if (value instanceof Expr) {
    return value;
  }
  if (typeof value === "boolean") {
    return constVal(value ? 1.0 : 0.0);
  }
  if (typeof value === "number") {
    return constVal(value);
  }
  throw new TypeError(`Unsupported operand type for KernelSpec Expr: ${typeof value}`);
}

function unaryOp(op: ExprOpName, a: ExprLike): Expr {
  return new Expr("op", { op, args: [coerceExpr(a)] });
}

function binaryOp(op: ExprOpName, a: ExprLike, b: ExprLike): Expr {
  return new Expr("op", { op, args: [coerceExpr(a), coerceExpr(b)] });
}

function ternaryOp(op: ExprOpName, a: ExprLike, b: ExprLike, c: ExprLike): Expr {
  return new Expr("op", { op, args: [coerceExpr(a), coerceExpr(b), coerceExpr(c)] });
}

export class Expr {
  readonly id: number;
  readonly kind: ExprKind;
  readonly op?: ExprOpName;
  readonly args: readonly Expr[];
  readonly payload: Readonly<Record<string, unknown>>;
  readonly computeType?: string;
  readonly noContraction: boolean;

  constructor(kind: ExprKind, init: ExprInit = {}) {
    this.id = nextExprId++;
    this.kind = kind;
    this.op = init.op;
    this.args = init.args ? [...init.args] : [];
    this.payload = init.payload ? { ...init.payload } : {};
    this.computeType = init.computeType;
    this.noContraction = Boolean(init.noContraction);
  }

  // --- Fluent arithmetic & comparison methods ---
  add(other: ExprLike): Expr { return binaryOp("ADD", this, other); }
  sub(other: ExprLike): Expr { return binaryOp("SUB", this, other); }
  mul(other: ExprLike): Expr { return binaryOp("MUL", this, other); }
  div(other: ExprLike): Expr { return binaryOp("DIV", this, other); }
  pow(other: ExprLike): Expr { return binaryOp("POW", this, other); }
  fmod(other: ExprLike): Expr { return binaryOp("FMOD", this, other); }
  remainder(other: ExprLike): Expr { return binaryOp("REMAINDER", this, other); }
  min(other: ExprLike): Expr { return binaryOp("MIN", this, other); }
  max(other: ExprLike): Expr { return binaryOp("MAX", this, other); }
  atan2(other: ExprLike): Expr { return binaryOp("ATAN2", this, other); }

  neg(): Expr { return unaryOp("NEG", this); }
  abs(): Expr { return unaryOp("ABS", this); }
  exp(): Expr { return unaryOp("EXP", this); }
  expm1(): Expr { return unaryOp("EXPM1", this); }
  log(): Expr { return unaryOp("LOG", this); }
  log1p(): Expr { return unaryOp("LOG1P", this); }
  log2(): Expr { return unaryOp("LOG2", this); }
  log10(): Expr { return unaryOp("LOG10", this); }
  sqrt(): Expr { return unaryOp("SQRT", this); }
  tanh(): Expr { return unaryOp("TANH", this); }
  sin(): Expr { return unaryOp("SIN", this); }
  cos(): Expr { return unaryOp("COS", this); }
  tan(): Expr { return unaryOp("TAN", this); }
  sinh(): Expr { return unaryOp("SINH", this); }
  cosh(): Expr { return unaryOp("COSH", this); }
  asin(): Expr { return unaryOp("ASIN", this); }
  acos(): Expr { return unaryOp("ACOS", this); }
  atan(): Expr { return unaryOp("ATAN", this); }
  asinh(): Expr { return unaryOp("ASINH", this); }
  acosh(): Expr { return unaryOp("ACOSH", this); }
  atanh(): Expr { return unaryOp("ATANH", this); }
  floor(): Expr { return unaryOp("FLOOR", this); }
  ceil(): Expr { return unaryOp("CEIL", this); }
  rint(): Expr { return unaryOp("RINT", this); }
  trunc(): Expr { return unaryOp("TRUNC", this); }
  round(): Expr { return unaryOp("ROUND", this); }
  sigmoid(): Expr { return sigmoid(this); }
  storageRound(): Expr { return storageRound(this); }

  lt(other: ExprLike): Expr { return binaryOp("CMP_LT", this, other); }
  le(other: ExprLike): Expr { return binaryOp("CMP_LE", this, other); }
  gt(other: ExprLike): Expr { return binaryOp("CMP_GT", this, other); }
  ge(other: ExprLike): Expr { return binaryOp("CMP_GE", this, other); }
  eq(other: ExprLike): Expr { return binaryOp("CMP_EQ", this, other); }
  ne(other: ExprLike): Expr { return binaryOp("CMP_NE", this, other); }

  and(other: ExprLike): Expr { return binaryOp("AND", this, other); }
  or(other: ExprLike): Expr { return binaryOp("OR", this, other); }
  not(): Expr { return unaryOp("NOT", this); }

  bitAnd(other: ExprLike): Expr { return binaryOp("BIT_AND", this, other); }
  bitOr(other: ExprLike): Expr { return binaryOp("BIT_OR", this, other); }
  bitXor(other: ExprLike): Expr { return binaryOp("BIT_XOR", this, other); }
  bitNot(): Expr { return unaryOp("BIT_NOT", this); }
  shl(other: ExprLike): Expr { return binaryOp("SHL", this, other); }
  shr(other: ExprLike): Expr { return binaryOp("SHR", this, other); }

  select(whenTrue: ExprLike, whenFalse: ExprLike): Expr {
    return ternaryOp("SELECT", this, whenTrue, whenFalse);
  }

  clamp(lo: ExprLike, hi: ExprLike): Expr {
    return binaryOp("MIN", binaryOp("MAX", this, lo), hi);
  }

  convert(toDtype: KernelDtype | string): Expr {
    return convert(this, toDtype);
  }

  bitcast(toDtype: KernelDtype | string): Expr {
    return bitcast(this, toDtype);
  }

  withComputeType(dtype: KernelDtype | string): Expr {
    return inComputeType(this, dtype);
  }

  withNoContraction(): Expr {
    return noContraction(this);
  }

  /** Serialize Expr DAG to KernelSpec JSON v1 with automatic CSE 'let' hoisting. */
  toJson(extraOutputs: readonly Expr[] = []): ExprGraphJson {
    const counts = new Map<number, number>();
    const visited = new Set<number>();
    const order: Expr[] = [];

    const childNodes = (node: Expr): Expr[] => {
      const children: Expr[] = [...node.args];
      if (node.kind === "input_last_axis_at") {
        children.push(node.payload["coord"] as Expr);
      } else if (node.kind === "input_gather") {
        children.push(...(node.payload["coords"] as readonly Expr[]));
      } else if (node.kind === "bounded_loop") {
        children.push(...(node.payload["initial"] as readonly Expr[]));
      } else if (node.kind === "loop_result") {
        children.push(node.payload["loop"] as Expr);
      }
      return children;
    };

    const visit = (node: Expr): void => {
      counts.set(node.id, (counts.get(node.id) ?? 0) + 1);
      if (visited.has(node.id)) {
        return;
      }
      visited.add(node.id);
      for (const child of childNodes(node)) {
        visit(child);
      }
      order.push(node);
    };

    visit(this);
    for (const eo of extraOutputs) {
      visit(eo);
    }

    const isTrivialLeaf = (node: Expr): boolean =>
      node.kind === "input" ||
      node.kind === "scalar" ||
      node.kind === "scalar_integral" ||
      node.kind === "const" ||
      node.kind === "position_word" ||
      node.kind === "output_coord" ||
      node.kind === "output_extent" ||
      node.kind === "reduce_position" ||
      node.kind === "loop_carried";

    const letDefs: Record<string, ExprNodeJson> = {};
    const letNames = new Map<number, string>();

    const emitRaw = (node: Expr, allowRef = true): ExprNodeJson => {
      if (allowRef && letNames.has(node.id)) {
        return { ref: letNames.get(node.id) };
      }

      let obj: ExprNodeJson;
      switch (node.kind) {
        case "input":
          obj = { input: node.payload["index"] };
          break;
        case "scalar":
          obj = { scalar: node.payload["index"] };
          break;
        case "scalar_integral":
          obj = { scalarIntegral: node.payload["index"] };
          break;
        case "const": {
          const val = node.payload["value"] as number;
          const encoded = Number.isNaN(val)
            ? "NaN"
            : !Number.isFinite(val)
              ? val > 0 ? "Infinity" : "-Infinity"
              : val;
          obj = { const: encoded };
          if (node.payload["positionCarrierConst"]) {
            obj["positionCarrierConst"] = true;
          }
          if (node.payload["computeCastConst"]) {
            obj["computeCastConst"] = true;
          }
          break;
        }
        case "position_word":
          obj = { positionWord: node.payload["word"] };
          break;
        case "output_coord":
          obj = { outputCoord: node.payload["axis"] };
          break;
        case "output_extent":
          obj = { outputExtent: node.payload["axis"] };
          break;
        case "reduce_position":
          obj = { reducePosition: true };
          break;
        case "loop_carried":
          obj = { loopCarried: node.payload["slot"] };
          if (node.payload["isBoolean"]) {
            obj["isBoolean"] = true;
          }
          break;
        case "input_shifted":
          obj = {
            inputShifted: {
              input: node.payload["input"],
              offset: node.payload["offset"],
            },
          };
          break;
        case "input_extent": {
          const ie: Record<string, unknown> = { input: node.payload["input"] };
          if ("selector" in node.payload && node.payload["selector"] !== undefined) {
            ie["selector"] = node.payload["selector"];
          } else {
            ie["axis"] = node.payload["axis"];
          }
          obj = { inputExtent: ie };
          break;
        }
        case "arg_param":
          obj = {
            argParam: {
              source: node.payload["source"],
              index: node.payload["index"],
            },
          };
          break;
        case "convert":
          obj = {
            op: "CONVERT",
            to: node.payload["to"],
            args: [emitRaw(node.args[0])],
          };
          break;
        case "bitcast":
          obj = {
            op: "BITCAST",
            to: node.payload["to"],
            args: [emitRaw(node.args[0])],
          };
          break;
        case "input_last_axis_at":
          obj = {
            op: "INPUT_LAST_AXIS_AT",
            input: node.payload["input"],
            coord: emitRaw(node.payload["coord"] as Expr),
          };
          break;
        case "input_gather":
          obj = {
            op: "INPUT_GATHER",
            input: node.payload["input"],
            coords: (node.payload["coords"] as readonly Expr[]).map((c) => emitRaw(c)),
          };
          break;
        case "bounded_loop": {
          const bodyRoot = node.payload["bodyRoot"] as Expr;
          const bodyExtra = node.payload["bodyExtra"] as readonly Expr[];
          obj = {
            op: "BOUNDED_LOOP",
            cap: node.payload["cap"],
            initial: (node.payload["initial"] as readonly Expr[]).map((ie) => emitRaw(ie)),
            body: bodyRoot.toJson(bodyExtra),
          };
          break;
        }
        case "loop_result":
          obj = {
            op: "LOOP_RESULT",
            loop: emitRaw(node.payload["loop"] as Expr),
            slot: node.payload["slot"],
          };
          break;
        case "op":
          obj = {
            op: node.op,
            args: node.args.map((a) => emitRaw(a)),
          };
          break;
        default:
          throw new Error(`Unknown Expr kind: ${String(node.kind)}`);
      }

      if (node.computeType !== undefined) {
        obj["computeType"] = node.computeType;
      }
      if (node.noContraction) {
        obj["noContraction"] = true;
      }
      return obj;
    };

    for (const node of order) {
      const cnt = counts.get(node.id) ?? 0;
      if (node.kind === "bounded_loop" || (cnt > 1 && !isTrivialLeaf(node))) {
        const varName = `v${Object.keys(letDefs).length}`;
        letDefs[varName] = emitRaw(node, false);
        letNames.set(node.id, varName);
      }
    }

    const rootJson = emitRaw(this);
    const hasLets = Object.keys(letDefs).length > 0;
    if (!hasLets && extraOutputs.length === 0) {
      return rootJson;
    }
    const graphObj: ExprGraphJson = {};
    if (hasLets) {
      graphObj.let = letDefs;
    }
    graphObj.root = rootJson;
    if (extraOutputs.length > 0) {
      graphObj.extraOutputs = extraOutputs.map((eo) => emitRaw(eo));
    }
    return graphObj;
  }
}

// --- Constructor & functional math helpers (100% of KernelSpec ExprOp surface) ---

export function inputVar(index: number): Expr {
  return new Expr("input", { payload: { index: Math.trunc(index) } });
}

export function scalarParam(index: number): Expr {
  return new Expr("scalar", { payload: { index: Math.trunc(index) } });
}

export function scalarIntegral(index: number): Expr {
  return new Expr("scalar_integral", { payload: { index: Math.trunc(index) } });
}

export function constVal(
  value: number,
  options: { positionCarrier?: boolean; computeCast?: boolean } = {},
): Expr {
  return new Expr("const", {
    payload: {
      value: Number(value),
      positionCarrierConst: Boolean(options.positionCarrier),
      computeCastConst: Boolean(options.computeCast),
    },
  });
}

export function storageRound(x: ExprLike): Expr { return unaryOp("STORAGE_ROUND", x); }
export function neg(x: ExprLike): Expr { return unaryOp("NEG", x); }
export function abs(x: ExprLike): Expr { return unaryOp("ABS", x); }
export function exp(x: ExprLike): Expr { return unaryOp("EXP", x); }
export function expm1(x: ExprLike): Expr { return unaryOp("EXPM1", x); }
export function log(x: ExprLike): Expr { return unaryOp("LOG", x); }
export function log1p(x: ExprLike): Expr { return unaryOp("LOG1P", x); }
export function log2(x: ExprLike): Expr { return unaryOp("LOG2", x); }
export function log10(x: ExprLike): Expr { return unaryOp("LOG10", x); }
export function sqrt(x: ExprLike): Expr { return unaryOp("SQRT", x); }
export function sqrtSeed(x: ExprLike): Expr { return unaryOp("SQRT_SEED", x); }
export function tanh(x: ExprLike): Expr { return unaryOp("TANH", x); }
export function sin(x: ExprLike): Expr { return unaryOp("SIN", x); }
export function cos(x: ExprLike): Expr { return unaryOp("COS", x); }
export function tan(x: ExprLike): Expr { return unaryOp("TAN", x); }
export function sinh(x: ExprLike): Expr { return unaryOp("SINH", x); }
export function cosh(x: ExprLike): Expr { return unaryOp("COSH", x); }
export function asin(x: ExprLike): Expr { return unaryOp("ASIN", x); }
export function acos(x: ExprLike): Expr { return unaryOp("ACOS", x); }
export function atan(x: ExprLike): Expr { return unaryOp("ATAN", x); }
export function asinh(x: ExprLike): Expr { return unaryOp("ASINH", x); }
export function acosh(x: ExprLike): Expr { return unaryOp("ACOSH", x); }
export function atanh(x: ExprLike): Expr { return unaryOp("ATANH", x); }
export function floor(x: ExprLike): Expr { return unaryOp("FLOOR", x); }
export function ceil(x: ExprLike): Expr { return unaryOp("CEIL", x); }
export function rint(x: ExprLike): Expr { return unaryOp("RINT", x); }
export function trunc(x: ExprLike): Expr { return unaryOp("TRUNC", x); }
export function roundTiesAway(x: ExprLike): Expr { return unaryOp("ROUND", x); }
export function erf(x: ExprLike): Expr { return unaryOp("ERF", x); }
export function erfc(x: ExprLike): Expr { return unaryOp("ERFC", x); }
export function lgamma(x: ExprLike): Expr { return unaryOp("LGAMMA", x); }
export function digamma(x: ExprLike): Expr { return unaryOp("DIGAMMA", x); }
export function polygamma(n: ExprLike, x: ExprLike): Expr { return binaryOp("POLYGAMMA", n, x); }
export function igamma(a: ExprLike, x: ExprLike): Expr { return binaryOp("IGAMMA", a, x); }
export function igammac(a: ExprLike, x: ExprLike): Expr { return binaryOp("IGAMMAC", a, x); }
export function fastExp(x: ExprLike): Expr { return unaryOp("FAST_EXP", x); }
export function fastExpApprox(x: ExprLike): Expr { return unaryOp("FAST_EXP_APPROX", x); }
export function expScaled(x: ExprLike, scale: ExprLike): Expr { return binaryOp("EXP_SCALED", x, scale); }
export function truth(x: ExprLike): Expr { return unaryOp("TRUTH", x); }
export function logicalNot(x: ExprLike): Expr { return unaryOp("NOT", x); }
export function bitNot(x: ExprLike): Expr { return unaryOp("BIT_NOT", x); }
export function highWord64(x: ExprLike): Expr { return unaryOp("HIGH_WORD_64", x); }

export function add(a: ExprLike, b: ExprLike): Expr { return binaryOp("ADD", a, b); }
export function sub(a: ExprLike, b: ExprLike): Expr { return binaryOp("SUB", a, b); }
export function mul(a: ExprLike, b: ExprLike): Expr { return binaryOp("MUL", a, b); }
export function div(a: ExprLike, b: ExprLike): Expr { return binaryOp("DIV", a, b); }
export function pow(a: ExprLike, b: ExprLike): Expr { return binaryOp("POW", a, b); }
export function min(a: ExprLike, b: ExprLike): Expr { return binaryOp("MIN", a, b); }
export function max(a: ExprLike, b: ExprLike): Expr { return binaryOp("MAX", a, b); }
export function atan2(y: ExprLike, x: ExprLike): Expr { return binaryOp("ATAN2", y, x); }
export function fmod(a: ExprLike, b: ExprLike): Expr { return binaryOp("FMOD", a, b); }
export function remainder(a: ExprLike, b: ExprLike): Expr { return binaryOp("REMAINDER", a, b); }
export function lt(a: ExprLike, b: ExprLike): Expr { return binaryOp("CMP_LT", a, b); }
export function le(a: ExprLike, b: ExprLike): Expr { return binaryOp("CMP_LE", a, b); }
export function gt(a: ExprLike, b: ExprLike): Expr { return binaryOp("CMP_GT", a, b); }
export function ge(a: ExprLike, b: ExprLike): Expr { return binaryOp("CMP_GE", a, b); }
export function eq(a: ExprLike, b: ExprLike): Expr { return binaryOp("CMP_EQ", a, b); }
export function ne(a: ExprLike, b: ExprLike): Expr { return binaryOp("CMP_NE", a, b); }
export function logicalAnd(a: ExprLike, b: ExprLike): Expr { return binaryOp("AND", a, b); }
export function logicalOr(a: ExprLike, b: ExprLike): Expr { return binaryOp("OR", a, b); }
export function bitAnd(a: ExprLike, b: ExprLike): Expr { return binaryOp("BIT_AND", a, b); }
export function bitOr(a: ExprLike, b: ExprLike): Expr { return binaryOp("BIT_OR", a, b); }
export function bitXor(a: ExprLike, b: ExprLike): Expr { return binaryOp("BIT_XOR", a, b); }
export function shl(a: ExprLike, b: ExprLike): Expr { return binaryOp("SHL", a, b); }
export function shr(a: ExprLike, b: ExprLike): Expr { return binaryOp("SHR", a, b); }
export function rotl(a: ExprLike, n: ExprLike): Expr { return binaryOp("ROTL", a, n); }
export function rotr(a: ExprLike, n: ExprLike): Expr { return binaryOp("ROTR", a, n); }
export function mulHi(a: ExprLike, b: ExprLike): Expr { return binaryOp("MUL_HI", a, b); }
export function wordsTo64(lo: ExprLike, hi: ExprLike): Expr { return binaryOp("WORDS_TO_64", lo, hi); }

export function fma(a: ExprLike, b: ExprLike, c: ExprLike): Expr { return ternaryOp("FMA", a, b, c); }
export function select(cond: ExprLike, whenTrue: ExprLike, whenFalse: ExprLike): Expr {
  return ternaryOp("SELECT", cond, whenTrue, whenFalse);
}
export const where = select;

export function sigmoid(x: ExprLike): Expr {
  const xv = coerceExpr(x);
  return div(constVal(1.0), add(constVal(1.0), exp(neg(xv))));
}

export function silu(x: ExprLike): Expr {
  const xv = coerceExpr(x);
  return mul(xv, sigmoid(xv));
}

export function relu(x: ExprLike): Expr {
  return max(coerceExpr(x), constVal(0.0));
}

export function clamp(x: ExprLike, lo: ExprLike, hi: ExprLike): Expr {
  return min(max(coerceExpr(x), lo), hi);
}

export function sign(x: ExprLike): Expr {
  const xv = coerceExpr(x);
  return select(
    gt(xv, 0.0),
    constVal(1.0),
    select(lt(xv, 0.0), constVal(-1.0), select(eq(xv, 0.0), constVal(0.0), xv)),
  );
}

export function cbrt(x: ExprLike): Expr {
  const xv = coerceExpr(x);
  return select(
    lt(xv, 0.0),
    neg(pow(neg(xv), constVal(1.0 / 3.0))),
    pow(xv, constVal(1.0 / 3.0)),
  );
}

export function hypot(a: ExprLike, b: ExprLike): Expr {
  const av = coerceExpr(a);
  const bv = coerceExpr(b);
  return sqrt(add(mul(av, av), mul(bv, bv)));
}

export function convert(x: ExprLike, toDtype: KernelDtype | string): Expr {
  return new Expr("convert", { args: [coerceExpr(x)], payload: { to: toDtype } });
}

export function bitcast(x: ExprLike, toDtype: KernelDtype | string): Expr {
  return new Expr("bitcast", { args: [coerceExpr(x)], payload: { to: toDtype } });
}

export function positionWord(word: number): Expr {
  return new Expr("position_word", { payload: { word: Math.trunc(word) } });
}

export function outputCoord(axis: number): Expr {
  return new Expr("output_coord", { payload: { axis: Math.trunc(axis) } });
}

export function outputExtent(axis: number): Expr {
  return new Expr("output_extent", { payload: { axis: Math.trunc(axis) } });
}

export function reducePosition(): Expr {
  return new Expr("reduce_position");
}

export function inputShifted(inputIndex: number, offset: number): Expr {
  return new Expr("input_shifted", {
    payload: { input: Math.trunc(inputIndex), offset: Math.trunc(offset) },
  });
}

export function inputExtent(
  inputIndex: number,
  opts: { axis?: number; selector?: "NUMEL" | "RANK" | string },
): Expr {
  const payload: Record<string, unknown> = { input: Math.trunc(inputIndex) };
  if (opts.selector !== undefined) {
    payload["selector"] = opts.selector;
  } else if (opts.axis !== undefined) {
    payload["axis"] = Math.trunc(opts.axis);
  } else {
    throw new Error("inputExtent requires either axis or selector ('NUMEL' | 'RANK')");
  }
  return new Expr("input_extent", { payload });
}

export function argParam(source: "I_ARG" | "T_ARG" | "B_ARG" | string, index: number): Expr {
  return new Expr("arg_param", { payload: { source, index: Math.trunc(index) } });
}

export function inputLastAxisAt(inputIndex: number, coord: ExprLike): Expr {
  return new Expr("input_last_axis_at", {
    payload: { input: Math.trunc(inputIndex), coord: coerceExpr(coord) },
  });
}

export function inputGather(inputIndex: number, coords: readonly ExprLike[]): Expr {
  return new Expr("input_gather", {
    payload: {
      input: Math.trunc(inputIndex),
      coords: coords.map((c) => coerceExpr(c)),
    },
  });
}

export function loopCarried(slot: number, isBoolean = false): Expr {
  return new Expr("loop_carried", {
    payload: { slot: Math.trunc(slot), isBoolean: Boolean(isBoolean) },
  });
}

export function boundedLoop(
  cap: number,
  initial: readonly ExprLike[],
  bodyFn: (...carried: Expr[]) => readonly ExprLike[],
  options: { booleanSlots?: readonly number[] } = {},
): Expr {
  const initExprs = initial.map((v) => coerceExpr(v));
  const boolSet = new Set(options.booleanSlots ?? []);
  const carried = initExprs.map((_, i) => loopCarried(i, boolSet.has(i)));
  const outs = bodyFn(...carried).map((e) => coerceExpr(e));
  if (outs.length !== initExprs.length + 1) {
    throw new Error(
      `boundedLoop body must return ${initExprs.length + 1} expressions ` +
        `(next values for ${initExprs.length} carried slots + boolean continue condition)`,
    );
  }
  return new Expr("bounded_loop", {
    payload: {
      cap: Math.trunc(cap),
      initial: initExprs,
      bodyRoot: outs[0],
      bodyExtra: outs.slice(1),
    },
  });
}

export function loopResult(loopExpr: Expr, slot: number): Expr {
  return new Expr("loop_result", {
    payload: { loop: loopExpr, slot: Math.trunc(slot) },
  });
}

export function noContraction(x: Expr): Expr {
  return new Expr(x.kind, {
    op: x.op,
    args: x.args,
    payload: { ...x.payload },
    computeType: x.computeType,
    noContraction: true,
  });
}

export function inComputeType(x: Expr, dtype: KernelDtype | string): Expr {
  return new Expr(x.kind, {
    op: x.op,
    args: x.args,
    payload: { ...x.payload },
    computeType: dtype,
    noContraction: x.noContraction,
  });
}

/** Convenient namespace collecting all Expr constructors and math ops. */
export const k = {
  inputVar,
  scalarParam,
  scalarIntegral,
  const: constVal,
  storageRound,
  neg,
  abs,
  exp,
  expm1,
  log,
  log1p,
  log2,
  log10,
  sqrt,
  sqrtSeed,
  tanh,
  sin,
  cos,
  tan,
  sinh,
  cosh,
  asin,
  acos,
  atan,
  asinh,
  acosh,
  atanh,
  floor,
  ceil,
  rint,
  trunc,
  round: roundTiesAway,
  erf,
  erfc,
  lgamma,
  digamma,
  polygamma,
  igamma,
  igammac,
  fastExp,
  fastExpApprox,
  expScaled,
  truth,
  not: logicalNot,
  bitNot,
  highWord64,
  add,
  sub,
  mul,
  div,
  pow,
  min,
  max,
  atan2,
  fmod,
  remainder,
  lt,
  le,
  gt,
  ge,
  eq,
  ne,
  and: logicalAnd,
  or: logicalOr,
  bitAnd,
  bitOr,
  bitXor,
  shl,
  shr,
  rotl,
  rotr,
  mulHi,
  wordsTo64,
  fma,
  select,
  where,
  sigmoid,
  silu,
  relu,
  clamp,
  sign,
  cbrt,
  hypot,
  convert,
  bitcast,
  positionWord,
  outputCoord,
  outputExtent,
  reducePosition,
  inputShifted,
  inputExtent,
  argParam,
  inputLastAxisAt,
  inputGather,
  loopCarried,
  boundedLoop,
  loopResult,
  noContraction,
  inComputeType,
} as const;
