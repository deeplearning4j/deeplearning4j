// Copyright (c) Eclipse Deeplearning4j
// SPDX-License-Identifier: Apache-2.0
// Zero-dependency JavaScript / TypeScript function converter (`fromJs`) targeting
// libnd4j KernelSpec JSON v1. Parses plain JS/TS arrow or named functions (Math.*,
// operators, ternary/if-else, const/let bindings, reductions, scans, norms, matmul
// composites) directly from `fn.toString()`.

import {
  Bundle,
  RowGraphBuilder,
  RowTArg,
  RowTensor,
  elementwiseKernel,
  normKernel,
  reductionKernel,
  scanKernel,
  type NormPassInput,
  type ScalarSpec,
} from "./builder.ts";
import {
  Expr,
  abs,
  acos,
  acosh,
  add,
  asin,
  asinh,
  atan,
  atan2,
  atanh,
  bitAnd,
  bitNot,
  bitOr,
  bitXor,
  cbrt,
  ceil,
  clamp,
  coerceExpr,
  constVal,
  cos,
  cosh,
  div,
  eq,
  erf,
  erfc,
  exp,
  expm1,
  floor,
  fma,
  fmod,
  ge,
  gt,
  hypot,
  inputVar,
  le,
  lgamma,
  log,
  log10,
  log1p,
  log2,
  logicalAnd,
  logicalNot,
  logicalOr,
  lt,
  max,
  min,
  mul,
  ne,
  neg,
  pow,
  remainder,
  rint,
  roundTiesAway,
  scalarParam,
  select,
  shl,
  shr,
  sigmoid,
  sign,
  silu,
  sin,
  sinh,
  sqrt,
  storageRound,
  sub,
  tan,
  tanh,
  trunc,
} from "./expr.ts";
import type { KernelCategory, KernelDtype, KernelOpSpec, OverrideMode, ShapeRule } from "./types.ts";

// --- Tiny JS/TS expression & statement lexer/parser (zero dependencies) ---

type TokenKind = "ident" | "number" | "punct" | "eof";

interface Token {
  kind: TokenKind;
  value: string;
  pos: number;
}

const MULTI_CHAR_PUNCTS = [
  "===", "!==", "**", "<=", ">=", "==", "!=", "&&", "||", "<<", ">>", "=>",
];

function tokenize(src: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;
  const n = src.length;

  while (i < n) {
    const ch = src[i];
    // Whitespace
    if (/\s/.test(ch)) {
      i++;
      continue;
    }
    // Line comment
    if (ch === "/" && src[i + 1] === "/") {
      i += 2;
      while (i < n && src[i] !== "\n") i++;
      continue;
    }
    // Block comment
    if (ch === "/" && src[i + 1] === "*") {
      i += 2;
      while (i < n && !(src[i] === "*" && src[i + 1] === "/")) i++;
      i += 2;
      continue;
    }
    // Numbers (int, float, scientific)
    if (/[0-9]/.test(ch) || (ch === "." && i + 1 < n && /[0-9]/.test(src[i + 1]))) {
      const start = i;
      while (i < n && /[0-9]/.test(src[i])) i++;
      if (i < n && src[i] === ".") {
        i++;
        while (i < n && /[0-9]/.test(src[i])) i++;
      }
      if (i < n && (src[i] === "e" || src[i] === "E")) {
        i++;
        if (i < n && (src[i] === "+" || src[i] === "-")) i++;
        while (i < n && /[0-9]/.test(src[i])) i++;
      }
      tokens.push({ kind: "number", value: src.slice(start, i), pos: start });
      continue;
    }
    // Identifiers / keywords
    if (/[A-Za-z_$]/.test(ch)) {
      const start = i;
      while (i < n && /[A-Za-z0-9_$]/.test(src[i])) i++;
      tokens.push({ kind: "ident", value: src.slice(start, i), pos: start });
      continue;
    }
    // Multi-char punctuation
    let matched = false;
    for (const p of MULTI_CHAR_PUNCTS) {
      if (src.startsWith(p, i)) {
        tokens.push({ kind: "punct", value: p, pos: i });
        i += p.length;
        matched = true;
        break;
      }
    }
    if (matched) continue;

    // Single-char punctuation
    tokens.push({ kind: "punct", value: ch, pos: i });
    i++;
  }
  tokens.push({ kind: "eof", value: "", pos: n });
  return tokens;
}

type AstNode =
  | { type: "number"; value: number }
  | { type: "bool"; value: boolean }
  | { type: "ident"; name: string }
  | { type: "member"; object: AstNode; property: string }
  | { type: "call"; callee: AstNode; args: AstNode[] }
  | { type: "unary"; op: string; arg: AstNode }
  | { type: "binary"; op: string; left: AstNode; right: AstNode }
  | { type: "ternary"; cond: AstNode; whenTrue: AstNode; whenFalse: AstNode };

interface ParsedParam {
  name: string;
  defaultValue?: number | boolean | null;
}

interface ParsedStatement {
  type: "var" | "return" | "if";
  name?: string;
  expr?: AstNode;
  cond?: AstNode;
  thenBranch?: ParsedStatement[];
  elseBranch?: ParsedStatement[];
}

interface ParsedFunction {
  name: string;
  params: ParsedParam[];
  body: ParsedStatement[];
}

class JsParser {
  private readonly tokens: Token[];
  private pos = 0;

  constructor(src: string) {
    this.tokens = tokenize(src);
  }

  private peek(offset = 0): Token {
    return this.tokens[Math.min(this.pos + offset, this.tokens.length - 1)];
  }

  private next(): Token {
    const t = this.peek();
    if (this.pos < this.tokens.length - 1) this.pos++;
    return t;
  }

  private match(value: string): boolean {
    if (this.peek().value === value) {
      this.next();
      return true;
    }
    return false;
  }

  private expect(value: string): Token {
    const t = this.next();
    if (t.value !== value) {
      throw new Error(`Expected '${value}' at pos ${t.pos}, got '${t.value}'`);
    }
    return t;
  }

  private skipTypeAnnotation(): void {
    // Skip optional `: Type` up to `,`, `=`, `)`, `{`, or `=>`.
    if (!this.match(":")) return;
    let angle = 0;
    let paren = 0;
    let bracket = 0;
    while (this.peek().kind !== "eof") {
      const v = this.peek().value;
      if (angle === 0 && paren === 0 && bracket === 0 && (v === "," || v === "=" || v === ")" || v === "{" || v === "=>")) {
        break;
      }
      if (v === "<") angle++;
      else if (v === ">") angle = Math.max(0, angle - 1);
      else if (v === "(") paren++;
      else if (v === ")") paren = Math.max(0, paren - 1);
      else if (v === "[") bracket++;
      else if (v === "]") bracket = Math.max(0, bracket - 1);
      this.next();
    }
  }

  parseFunction(): ParsedFunction {
    let fnName = "";
    if (this.match("export")) {
      this.match("default");
    }
    if (this.match("function")) {
      if (this.peek().kind === "ident") {
        fnName = this.next().value;
      }
      const params = this.parseParamList();
      this.skipTypeAnnotation();
      const body = this.parseBlock();
      return { name: fnName, params, body };
    }

    // Arrow function: (a, b = 1) => ... OR x => ...
    let params: ParsedParam[];
    if (this.peek().value === "(") {
      params = this.parseParamList();
      this.skipTypeAnnotation();
    } else if (this.peek().kind === "ident") {
      params = [{ name: this.next().value }];
    } else {
      throw new Error(`Unsupported function syntax starting with '${this.peek().value}'`);
    }
    this.expect("=>");
    let body: ParsedStatement[];
    if (this.peek().value === "{") {
      body = this.parseBlock();
    } else {
      body = [{ type: "return", expr: this.parseExpr() }];
    }
    return { name: fnName, params, body };
  }

  private parseParamList(): ParsedParam[] {
    this.expect("(");
    const params: ParsedParam[] = [];
    while (this.peek().value !== ")" && this.peek().kind !== "eof") {
      const nameTok = this.next();
      if (nameTok.kind !== "ident") {
        throw new Error(`Expected parameter identifier at pos ${nameTok.pos}, got '${nameTok.value}'`);
      }
      this.skipTypeAnnotation();
      const param: ParsedParam = { name: nameTok.value };
      if (this.match("=")) {
        const defNode = this.parseExpr();
        param.defaultValue = evalConstantAst(defNode);
      }
      params.push(param);
      if (!this.match(",")) break;
    }
    this.expect(")");
    return params;
  }

  private parseBlock(): ParsedStatement[] {
    this.expect("{");
    const stmts: ParsedStatement[] = [];
    while (this.peek().value !== "}" && this.peek().kind !== "eof") {
      stmts.push(this.parseStatement());
    }
    this.expect("}");
    return stmts;
  }

  private parseStatement(): ParsedStatement {
    const t = this.peek();
    if (t.value === "const" || t.value === "let" || t.value === "var") {
      this.next();
      const id = this.next();
      if (id.kind !== "ident") {
        throw new Error(`Expected variable name after '${t.value}' at pos ${id.pos}`);
      }
      this.skipTypeAnnotation();
      this.expect("=");
      const expr = this.parseExpr();
      this.match(";");
      return { type: "var", name: id.value, expr };
    }
    if (t.value === "return") {
      this.next();
      const expr = this.parseExpr();
      this.match(";");
      return { type: "return", expr };
    }
    if (t.value === "if") {
      this.next();
      this.expect("(");
      const cond = this.parseExpr();
      this.expect(")");
      const thenBranch = this.peek().value === "{" ? this.parseBlock() : [this.parseStatement()];
      let elseBranch: ParsedStatement[] | undefined;
      if (this.match("else")) {
        elseBranch = this.peek().value === "{" ? this.parseBlock() : [this.parseStatement()];
      }
      return { type: "if", cond, thenBranch, elseBranch };
    }
    throw new Error(`Unsupported statement starting with '${t.value}' at pos ${t.pos}`);
  }

  parseExpr(): AstNode {
    return this.parseTernary();
  }

  private parseTernary(): AstNode {
    const cond = this.parseLogicalOr();
    if (this.match("?")) {
      const whenTrue = this.parseExpr();
      this.expect(":");
      const whenFalse = this.parseExpr();
      return { type: "ternary", cond, whenTrue, whenFalse };
    }
    return cond;
  }

  private parseLogicalOr(): AstNode {
    let left = this.parseLogicalAnd();
    while (this.match("||")) {
      left = { type: "binary", op: "||", left, right: this.parseLogicalAnd() };
    }
    return left;
  }

  private parseLogicalAnd(): AstNode {
    let left = this.parseBitOr();
    while (this.match("&&")) {
      left = { type: "binary", op: "&&", left, right: this.parseBitOr() };
    }
    return left;
  }

  private parseBitOr(): AstNode {
    let left = this.parseBitXor();
    while (this.match("|")) {
      left = { type: "binary", op: "|", left, right: this.parseBitXor() };
    }
    return left;
  }

  private parseBitXor(): AstNode {
    let left = this.parseBitAnd();
    while (this.match("^")) {
      left = { type: "binary", op: "^", left, right: this.parseBitAnd() };
    }
    return left;
  }

  private parseBitAnd(): AstNode {
    let left = this.parseEquality();
    while (this.match("&")) {
      left = { type: "binary", op: "&", left, right: this.parseEquality() };
    }
    return left;
  }

  private parseEquality(): AstNode {
    let left = this.parseRelational();
    while (true) {
      const v = this.peek().value;
      if (v === "===" || v === "==" || v === "!==" || v === "!=") {
        this.next();
        left = { type: "binary", op: v, left, right: this.parseRelational() };
      } else {
        break;
      }
    }
    return left;
  }

  private parseRelational(): AstNode {
    let left = this.parseShift();
    while (true) {
      const v = this.peek().value;
      if (v === "<" || v === "<=" || v === ">" || v === ">=") {
        this.next();
        left = { type: "binary", op: v, left, right: this.parseShift() };
      } else {
        break;
      }
    }
    return left;
  }

  private parseShift(): AstNode {
    let left = this.parseAdditive();
    while (true) {
      const v = this.peek().value;
      if (v === "<<" || v === ">>") {
        this.next();
        left = { type: "binary", op: v, left, right: this.parseAdditive() };
      } else {
        break;
      }
    }
    return left;
  }

  private parseAdditive(): AstNode {
    let left = this.parseMultiplicative();
    while (true) {
      const v = this.peek().value;
      if (v === "+" || v === "-") {
        this.next();
        left = { type: "binary", op: v, left, right: this.parseMultiplicative() };
      } else {
        break;
      }
    }
    return left;
  }

  private parseMultiplicative(): AstNode {
    let left = this.parseExponent();
    while (true) {
      const v = this.peek().value;
      if (v === "*" || v === "/" || v === "%") {
        this.next();
        left = { type: "binary", op: v, left, right: this.parseExponent() };
      } else {
        break;
      }
    }
    return left;
  }

  private parseExponent(): AstNode {
    const base = this.parseUnary();
    if (this.match("**")) {
      return { type: "binary", op: "**", left: base, right: this.parseExponent() };
    }
    return base;
  }

  private parseUnary(): AstNode {
    const v = this.peek().value;
    if (v === "-" || v === "+" || v === "!" || v === "~") {
      this.next();
      return { type: "unary", op: v, arg: this.parseUnary() };
    }
    return this.parsePostfix();
  }

  private parsePostfix(): AstNode {
    let node = this.parsePrimary();
    while (true) {
      if (this.match(".")) {
        const prop = this.next();
        node = { type: "member", object: node, property: prop.value };
      } else if (this.match("(")) {
        const args: AstNode[] = [];
        while (this.peek().value !== ")" && this.peek().kind !== "eof") {
          args.push(this.parseExpr());
          if (!this.match(",")) break;
        }
        this.expect(")");
        node = { type: "call", callee: node, args };
      } else {
        break;
      }
    }
    return node;
  }

  private parsePrimary(): AstNode {
    const t = this.next();
    if (t.kind === "number") {
      return { type: "number", value: Number(t.value) };
    }
    if (t.kind === "ident") {
      if (t.value === "true") return { type: "bool", value: true };
      if (t.value === "false") return { type: "bool", value: false };
      if (t.value === "null" || t.value === "undefined") return { type: "ident", name: t.value };
      if (t.value === "NaN") return { type: "number", value: Number.NaN };
      if (t.value === "Infinity") return { type: "number", value: Number.POSITIVE_INFINITY };
      return { type: "ident", name: t.value };
    }
    if (t.value === "(") {
      const inner = this.parseExpr();
      this.expect(")");
      return inner;
    }
    throw new Error(`Unexpected token '${t.value}' at pos ${t.pos}`);
  }
}

function evalConstantAst(node: AstNode): number | boolean | null {
  if (node.type === "number") return node.value;
  if (node.type === "bool") return node.value;
  if (node.type === "ident" && (node.name === "null" || node.name === "undefined")) return null;
  if (node.type === "unary" && node.op === "-") {
    const v = evalConstantAst(node.arg);
    if (typeof v === "number") return -v;
  }
  if (node.type === "unary" && node.op === "+") {
    const v = evalConstantAst(node.arg);
    if (typeof v === "number") return +v;
  }
  throw new Error(`Default parameter value must be a constant literal`);
}

function flattenStatementsToExpr(stmts: readonly ParsedStatement[], env: Map<string, AstNode>): AstNode {
  for (const s of stmts) {
    if (s.type === "var" && s.name && s.expr) {
      env.set(s.name, substituteAst(s.expr, env));
    } else if (s.type === "return" && s.expr) {
      return substituteAst(s.expr, env);
    } else if (s.type === "if" && s.cond && s.thenBranch && s.elseBranch) {
      const c = substituteAst(s.cond, env);
      const t = flattenStatementsToExpr(s.thenBranch, new Map(env));
      const f = flattenStatementsToExpr(s.elseBranch, new Map(env));
      return { type: "ternary", cond: c, whenTrue: t, whenFalse: f };
    }
  }
  throw new Error("Function body must end with a return statement");
}

function substituteAst(node: AstNode, env: Map<string, AstNode>): AstNode {
  switch (node.type) {
    case "number":
    case "bool":
      return node;
    case "ident":
      return env.get(node.name) ?? node;
    case "member":
      return { type: "member", object: substituteAst(node.object, env), property: node.property };
    case "call":
      return {
        type: "call",
        callee: substituteAst(node.callee, env),
        args: node.args.map((a) => substituteAst(a, env)),
      };
    case "unary":
      return { type: "unary", op: node.op, arg: substituteAst(node.arg, env) };
    case "binary":
      return {
        type: "binary",
        op: node.op,
        left: substituteAst(node.left, env),
        right: substituteAst(node.right, env),
      };
    case "ternary":
      return {
        type: "ternary",
        cond: substituteAst(node.cond, env),
        whenTrue: substituteAst(node.whenTrue, env),
        whenFalse: substituteAst(node.whenFalse, env),
      };
  }
}

function calleeName(node: AstNode): string | null {
  if (node.type === "ident") return node.name;
  if (node.type === "member" && node.object.type === "ident") {
    return `${node.object.name}.${node.property}`;
  }
  return null;
}

const MATH_CONSTANTS: Record<string, number> = {
  "Math.PI": Math.PI,
  "Math.E": Math.E,
  "Math.SQRT2": Math.SQRT2,
  "Math.SQRT1_2": Math.SQRT1_2,
  "Math.LN2": Math.LN2,
  "Math.LN10": Math.LN10,
  "Math.LOG2E": Math.LOG2E,
  "Math.LOG10E": Math.LOG10E,
};

function lowerAstToExpr(node: AstNode, bindings: Map<string, Expr>): Expr {
  switch (node.type) {
    case "number":
      return constVal(node.value);
    case "bool":
      return constVal(node.value ? 1.0 : 0.0);
    case "ident": {
      const bound = bindings.get(node.name);
      if (!bound) {
        throw new Error(`Unbound identifier '${node.name}' in KernelSpec JS expression`);
      }
      return bound;
    }
    case "member": {
      const full = calleeName(node);
      if (full && full in MATH_CONSTANTS) {
        return constVal(MATH_CONSTANTS[full]);
      }
      throw new Error(`Unsupported member expression '${full ?? node.property}'`);
    }
    case "unary": {
      const a = lowerAstToExpr(node.arg, bindings);
      switch (node.op) {
        case "-": return neg(a);
        case "+": return a;
        case "!": return logicalNot(a);
        case "~": return bitNot(a);
        default: throw new Error(`Unsupported unary operator '${node.op}'`);
      }
    }
    case "binary": {
      const l = lowerAstToExpr(node.left, bindings);
      const r = lowerAstToExpr(node.right, bindings);
      switch (node.op) {
        case "+": return add(l, r);
        case "-": return sub(l, r);
        case "*": return mul(l, r);
        case "/": return div(l, r);
        case "**": return pow(l, r);
        case "%": return fmod(l, r);
        case "<": return lt(l, r);
        case "<=": return le(l, r);
        case ">": return gt(l, r);
        case ">=": return ge(l, r);
        case "===":
        case "==":
          return eq(l, r);
        case "!==":
        case "!=":
          return ne(l, r);
        case "&&": return logicalAnd(l, r);
        case "||": return logicalOr(l, r);
        case "&": return bitAnd(l, r);
        case "|": return bitOr(l, r);
        case "^": return bitXor(l, r);
        case "<<": return shl(l, r);
        case ">>": return shr(l, r);
        default: throw new Error(`Unsupported binary operator '${node.op}'`);
      }
    }
    case "ternary": {
      const c = lowerAstToExpr(node.cond, bindings);
      const t = lowerAstToExpr(node.whenTrue, bindings);
      const f = lowerAstToExpr(node.whenFalse, bindings);
      return select(c, t, f);
    }
    case "call": {
      const fn = calleeName(node.callee);
      const a = node.args.map((arg) => lowerAstToExpr(arg, bindings));
      const shortName = fn?.startsWith("Math.") ? fn.slice(5) : fn?.startsWith("k.") ? fn.slice(2) : fn;
      switch (shortName) {
        case "abs": return abs(a[0]);
        case "exp": return exp(a[0]);
        case "expm1": return expm1(a[0]);
        case "log": return log(a[0]);
        case "log1p": return log1p(a[0]);
        case "log2": return log2(a[0]);
        case "log10": return log10(a[0]);
        case "sqrt": return sqrt(a[0]);
        case "cbrt": return cbrt(a[0]);
        case "tanh": return tanh(a[0]);
        case "sin": return sin(a[0]);
        case "cos": return cos(a[0]);
        case "tan": return tan(a[0]);
        case "sinh": return sinh(a[0]);
        case "cosh": return cosh(a[0]);
        case "asin": return asin(a[0]);
        case "acos": return acos(a[0]);
        case "atan": return atan(a[0]);
        case "asinh": return asinh(a[0]);
        case "acosh": return acosh(a[0]);
        case "atanh": return atanh(a[0]);
        case "floor": return floor(a[0]);
        case "ceil": return ceil(a[0]);
        case "trunc": return trunc(a[0]);
        case "round": return roundTiesAway(a[0]);
        case "rint": return rint(a[0]);
        case "sign": return sign(a[0]);
        case "fround": return storageRound(a[0]);
        case "min": return a.reduce((acc, cur) => min(acc, cur));
        case "max": return a.reduce((acc, cur) => max(acc, cur));
        case "pow": return pow(a[0], a[1]);
        case "atan2": return atan2(a[0], a[1]);
        case "hypot": return hypot(a[0], a[1]);
        case "fmod": return fmod(a[0], a[1]);
        case "remainder": return remainder(a[0], a[1]);
        case "fma": return fma(a[0], a[1], a[2]);
        case "where":
        case "select":
          return select(a[0], a[1], a[2]);
        case "clip":
        case "clamp":
          return clamp(a[0], a[1], a[2]);
        case "sigmoid": return sigmoid(a[0]);
        case "silu": return silu(a[0]);
        case "erf": return erf(a[0]);
        case "erfc": return erfc(a[0]);
        case "lgamma": return lgamma(a[0]);
        case "isNaN":
        case "Number.isNaN":
          return ne(a[0], a[0]);
        case "isFinite":
        case "Number.isFinite":
          return eq(sub(a[0], a[0]), constVal(0.0));
        default:
          throw new Error(`Unsupported function call '${fn ?? "unknown"}' in KernelSpec JS expression`);
      }
    }
  }
}

// --- Pattern detection for reductions, scans, norms, and RowGraph composites ---

function findCalls(node: AstNode, pred: (name: string) => boolean, out: { name: string; node: Extract<AstNode, { type: "call" }> }[] = []): { name: string; node: Extract<AstNode, { type: "call" }> }[] {
  switch (node.type) {
    case "call": {
      const name = calleeName(node.callee);
      if (name && pred(name)) {
        out.push({ name, node });
      }
      for (const arg of node.args) findCalls(arg, pred, out);
      break;
    }
    case "member":
      findCalls(node.object, pred, out);
      break;
    case "unary":
      findCalls(node.arg, pred, out);
      break;
    case "binary":
      findCalls(node.left, pred, out);
      findCalls(node.right, pred, out);
      break;
    case "ternary":
      findCalls(node.cond, pred, out);
      findCalls(node.whenTrue, pred, out);
      findCalls(node.whenFalse, pred, out);
      break;
    default:
      break;
  }
  return out;
}

function replaceCallNode(node: AstNode, target: AstNode, replacement: AstNode): AstNode {
  if (node === target) return replacement;
  switch (node.type) {
    case "call":
      return {
        type: "call",
        callee: replaceCallNode(node.callee, target, replacement),
        args: node.args.map((a) => replaceCallNode(a, target, replacement)),
      };
    case "member":
      return { type: "member", object: replaceCallNode(node.object, target, replacement), property: node.property };
    case "unary":
      return { type: "unary", op: node.op, arg: replaceCallNode(node.arg, target, replacement) };
    case "binary":
      return {
        type: "binary",
        op: node.op,
        left: replaceCallNode(node.left, target, replacement),
        right: replaceCallNode(node.right, target, replacement),
      };
    case "ternary":
      return {
        type: "ternary",
        cond: replaceCallNode(node.cond, target, replacement),
        whenTrue: replaceCallNode(node.whenTrue, target, replacement),
        whenFalse: replaceCallNode(node.whenFalse, target, replacement),
      };
    default:
      return node;
  }
}

function stripNamespace(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot >= 0 ? name.slice(dot + 1) : name;
}

const REDUCTION_NAMES = new Set(["sum", "mean", "prod", "reduceMax", "reduceMin"]);
const SCAN_NAMES = new Set(["cumsum", "cumprod"]);

function isKeepDimsCall(call: Extract<AstNode, { type: "call" }>): boolean {
  if (call.args.length >= 3) {
    const kd = call.args[2];
    if (kd.type === "bool" && kd.value) return true;
  }
  return false;
}

function astReferencesIdent(node: AstNode, ident: string): boolean {
  switch (node.type) {
    case "ident": return node.name === ident;
    case "member": return astReferencesIdent(node.object, ident);
    case "unary": return astReferencesIdent(node.arg, ident);
    case "binary": return astReferencesIdent(node.left, ident) || astReferencesIdent(node.right, ident);
    case "ternary":
      return (
        astReferencesIdent(node.cond, ident) ||
        astReferencesIdent(node.whenTrue, ident) ||
        astReferencesIdent(node.whenFalse, ident)
      );
    case "call":
      return astReferencesIdent(node.callee, ident) || node.args.some((a) => astReferencesIdent(a, ident));
    default:
      return false;
  }
}

function lowerStatementsToExpr(stmts: readonly ParsedStatement[], bindings: Map<string, Expr>): Expr {
  const env = new Map(bindings);
  for (const s of stmts) {
    if (s.type === "var" && s.name && s.expr) {
      env.set(s.name, lowerAstToExpr(s.expr, env));
    } else if (s.type === "return" && s.expr) {
      return lowerAstToExpr(s.expr, env);
    } else if (s.type === "if" && s.cond && s.thenBranch && s.elseBranch) {
      const c = lowerAstToExpr(s.cond, env);
      const t = lowerStatementsToExpr(s.thenBranch, env);
      const f = lowerStatementsToExpr(s.elseBranch, env);
      return select(c, t, f);
    }
  }
  throw new Error("Function body must end with a return statement");
}

// --- Public `fromJs` options & converter ---

export interface FromJsOptions {
  name?: string;
  dtypes?: readonly (KernelDtype | string)[];
  category?: KernelCategory | string;
  shapeRule?: ShapeRule | string;
  override?: OverrideMode;
  rank?: number;
  /** Optional explicit JS/TS reference oracle (if omitted, `fromJs` builds one automatically). */
  referenceFn?: (...args: unknown[]) => unknown;
}

/**
 * Compile a plain JavaScript / TypeScript math function directly into a libnd4j
 * KernelSpec JSON v1 op definition.
 *
 * Automatically classifies:
 *   - Elementwise (`Math.*`, arithmetic, comparisons, ternary/if-else, CSE `let` hoisting)
 *   - Reductions (`sum`, `mean`, `prod`, `reduceMax`, `reduceMin`, including pre/post expressions)
 *   - Cumulative scans (`cumsum`, `cumprod`)
 *   - Authored multi-pass normalizations (e.g. `x / Math.sqrt(mean(x * x, -1, true) + eps) * gain`)
 *   - Composite `RowGraph`s (`matmul(x, w) + matmul(matmul(x, a), b) * scale`)
 */
export function fromJs(fn: (...args: any[]) => any, opts: FromJsOptions = {}): KernelOpSpec {
  const src = fn.toString();
  const parsed = new JsParser(src).parseFunction();
  const opName = opts.name ?? (parsed.name || "custom_ts_op");
  const rootAst = flattenStatementsToExpr(parsed.body, new Map());

  // Partition parameters into tensor inputs, control params (axis/keepdims), and scalar tArgs.
  const tensorParams: ParsedParam[] = [];
  const scalarParams: ParsedParam[] = [];
  for (const p of parsed.params) {
    if (p.name === "axis" || p.name === "keepdims" || p.name === "keepDims") {
      continue;
    }
    if (p.defaultValue !== undefined && p.defaultValue !== null && typeof p.defaultValue === "number") {
      scalarParams.push(p);
    } else {
      tensorParams.push(p);
    }
  }

  const scalarSpecs: ScalarSpec[] = scalarParams.map((p, idx) => ({
    name: p.name,
    tArgIndex: idx,
    defaultValue: Number(p.defaultValue),
    required: false,
  }));

  // 1. Check for cumulative scans: cumsum / cumprod
  const scanCalls = findCalls(rootAst, (n) => SCAN_NAMES.has(stripNamespace(n)));
  if (scanCalls.length === 1 && scanCalls[0].node === rootAst) {
    const base = stripNamespace(scanCalls[0].name);
    const monoid = base === "cumsum" ? "ADD" : "MUL";
    const spec = scanKernel({
      name: opName,
      monoid,
      dtypes: opts.dtypes ?? ["F32", "F64", "I32", "I64"],
      override: opts.override,
      referenceFn: opts.referenceFn,
    });
    spec._meta = { kind: "scan", monoid };
    return spec;
  }

  // 2. Check for RowGraph composites containing matmul(...)
  const matmulCalls = findCalls(rootAst, (n) => stripNamespace(n) === "matmul");
  if (matmulCalls.length > 0) {
    const g = new RowGraphBuilder(opts.rank ?? 2);
    const rowEnv = new Map<string, RowTensor | RowTArg>();
    tensorParams.forEach((p, i) => rowEnv.set(p.name, g.input(i)));
    scalarParams.forEach((p, i) => rowEnv.set(p.name, new RowTArg(Number(p.defaultValue), i)));

    const lowerRow = (node: AstNode): RowTensor | RowTArg | number => {
      if (node.type === "number") return node.value;
      if (node.type === "ident") {
        const v = rowEnv.get(node.name);
        if (v === undefined) throw new Error(`Unbound identifier '${node.name}' in composite`);
        return v;
      }
      if (node.type === "unary" && node.op === "-") {
        const a = lowerRow(node.arg);
        if (a instanceof RowTensor) return a.neg();
        if (typeof a === "number") return -a;
        throw new Error("Cannot negate RowTArg in composite");
      }
      if (node.type === "call" && stripNamespace(calleeName(node.callee) ?? "") === "matmul") {
        const a = lowerRow(node.args[0]);
        const b = lowerRow(node.args[1]);
        if (!(a instanceof RowTensor) || !(b instanceof RowTensor)) {
          throw new Error("matmul operands must be tensors");
        }
        return a.matmul(b);
      }
      if (node.type === "binary") {
        const l = lowerRow(node.left);
        const r = lowerRow(node.right);
        const asTensorOp = (t: RowTensor, other: RowTensor | RowTArg | number, op: string): RowTensor => {
          if (op === "+") return t.add(other);
          if (op === "-") return t.sub(other);
          if (op === "*") return t.mul(other);
          if (op === "/") return t.div(other);
          throw new Error(`Unsupported composite binary op '${op}'`);
        };
        if (l instanceof RowTensor) return asTensorOp(l, r, node.op);
        if (r instanceof RowTensor && (node.op === "+" || node.op === "*")) {
          return asTensorOp(r, l, node.op);
        }
        throw new Error(`Unsupported scalar-only expression inside RowGraph composite`);
      }
      throw new Error(`Unsupported AST node '${node.type}' inside RowGraph composite`);
    };

    const outVal = lowerRow(rootAst);
    if (!(outVal instanceof RowTensor)) {
      throw new Error("RowGraph composite must produce a tensor");
    }
    const comp = g.finish([outVal], tensorParams.length);
    const spec: KernelOpSpec = {
      name: opName,
      category: opts.category ?? "MATMUL",
      numInputs: tensorParams.length,
      dtypes: [...(opts.dtypes ?? ["F32", "F64"])],
      shapeRule: "ROW_GRAPH_PROPAGATE",
      composite: comp,
    };
    if (opts.override !== undefined && opts.override !== false) {
      spec.override = opts.override;
    }
    if (opts.referenceFn) {
      spec._jsFn = opts.referenceFn;
    }
    spec._meta = {
      kind: "composite",
      scalarDefaults: scalarParams.map((p) => Number(p.defaultValue)),
    };
    return spec;
  }

  // 3. Check for reductions or authored multi-pass normalizations
  const redCalls = findCalls(rootAst, (n) => REDUCTION_NAMES.has(stripNamespace(n)));
  if (redCalls.length > 0) {
    const primaryInputName = tensorParams[0].name;
    const anyKeepDims = redCalls.some((rc) => isKeepDimsCall(rc.node));
    // If root combines the original input tensor with a keepdims reduction -> authored norm!
    const rootWithoutReds = redCalls.reduce<AstNode>(
      (acc, rc, idx) => replaceCallNode(acc, rc.node, { type: "ident", name: `__pass_${idx}` }),
      rootAst,
    );
    const usesRawInputOutsideRed = astReferencesIdent(rootWithoutReds, primaryInputName);

    if (anyKeepDims || usesRawInputOutsideRed) {
      // Multi-pass authored normalization (e.g. RMSNorm, LayerNorm)
      const passes: NormPassInput[] = [];
      const passBindings = new Map<string, Expr>();
      passBindings.set(primaryInputName, inputVar(0));
      scalarParams.forEach((p, idx) => passBindings.set(p.name, scalarParam(idx)));

      for (let i = 0; i < redCalls.length; i++) {
        const rc = redCalls[i];
        const base = stripNamespace(rc.name);
        const argBindings = new Map<string, Expr>();
        argBindings.set(primaryInputName, inputVar(0));
        for (let prev = 0; prev < i; prev++) {
          argBindings.set(`__pass_${prev}`, inputVar(1 + prev));
        }
        scalarParams.forEach((p, idx) => argBindings.set(p.name, scalarParam(idx)));

        let mapAst = rc.node.args[0];
        for (let prev = 0; prev < i; prev++) {
          mapAst = replaceCallNode(mapAst, redCalls[prev].node, { type: "ident", name: `__pass_${prev}` });
        }
        const mapExpr = lowerAstToExpr(mapAst, argBindings);
        const kind = base === "reduceMax" ? "MAX" : base === "reduceMin" ? "MIN" : "SUM";
        const finalizeExpr = base === "mean" ? div(inputVar(0), inputVar(1)) : undefined;
        passes.push({ kind, mapExpr, finalizeExpr });
        passBindings.set(`__pass_${i}`, inputVar(1 + i));
      }

      // Remaining tensor params (e.g. gain, bias) bind after input(0) and pass stats!
      for (let p = 1; p < tensorParams.length; p++) {
        passBindings.set(tensorParams[p].name, inputVar(1 + passes.length + (p - 1)));
      }
      const epilogueExpr = lowerAstToExpr(rootWithoutReds, passBindings);
      const spec = normKernel({
        name: opName,
        numParams: tensorParams.length - 1,
        passes,
        epilogue: epilogueExpr,
        readsEpsilon: scalarSpecs.length > 0,
        epsilonDefault: scalarSpecs.length > 0 ? scalarSpecs[0].defaultValue : 1e-6,
        dtypes: opts.dtypes ?? ["F32", "F64"],
        override: opts.override,
        referenceFn: opts.referenceFn,
      });
      spec._meta = { kind: "norm", numParams: tensorParams.length - 1 };
      return spec;
    }

    // Pure reduction (e.g. np.sqrt(np.mean(x * x)))
    if (redCalls.length !== 1) {
      throw new Error(`Pure reduction expects exactly 1 reduction call, found ${redCalls.length}`);
    }
    const rc = redCalls[0];
    const base = stripNamespace(rc.name);
    const mapBindings = new Map<string, Expr>();
    mapBindings.set(primaryInputName, inputVar(1)); // combine's input(1) is element x
    scalarParams.forEach((p, idx) => mapBindings.set(p.name, storageRound(scalarParam(idx))));
    const mappedElem = lowerAstToExpr(rc.node.args[0], mapBindings);

    let initExpr: Expr;
    let combineFn: (acc: Expr, x: Expr) => Expr;
    let identity: string;
    if (base === "sum" || base === "mean") {
      initExpr = constVal(0.0);
      combineFn = (acc) => add(acc, mappedElem);
      identity = "ZERO";
    } else if (base === "prod") {
      initExpr = constVal(1.0);
      combineFn = (acc) => mul(acc, mappedElem);
      identity = "ONE";
    } else if (base === "reduceMax") {
      initExpr = constVal(Number.NEGATIVE_INFINITY);
      combineFn = (acc) => max(acc, mappedElem);
      identity = "NEG_INF";
    } else {
      initExpr = constVal(Number.POSITIVE_INFINITY);
      combineFn = (acc) => min(acc, mappedElem);
      identity = "POS_INF";
    }

    const finBindings = new Map<string, Expr>();
    const redVal = base === "mean" ? div(inputVar(0), inputVar(1)) : inputVar(0);
    finBindings.set("__pass_0", redVal);
    scalarParams.forEach((p, idx) => finBindings.set(p.name, storageRound(scalarParam(idx))));
    const finalizeExpr = lowerAstToExpr(rootWithoutReds, finBindings);

    const hasNonTrivialFinalize =
      base === "mean" || rootWithoutReds.type !== "ident" || rootWithoutReds.name !== "__pass_0";

    const spec = reductionKernel({
      name: opName,
      init: initExpr,
      combine: combineFn,
      finalize: hasNonTrivialFinalize ? () => finalizeExpr : undefined,
      identity,
      scalars: scalarSpecs,
      dtypes: opts.dtypes ?? ["F32", "F64"],
      override: opts.override,
      referenceFn: opts.referenceFn,
    });
    spec._meta = { kind: "reduction", base };
    return spec;
  }

  // 4. Plain elementwise function!
  const bindings = new Map<string, Expr>();
  tensorParams.forEach((p, i) => bindings.set(p.name, inputVar(i)));
  scalarParams.forEach((p, i) => bindings.set(p.name, storageRound(scalarParam(i))));
  const bodyExpr = lowerStatementsToExpr(parsed.body, bindings);

  const spec = elementwiseKernel({
    name: opName,
    numInputs: tensorParams.length,
    scalars: scalarSpecs,
    category: opts.category,
    dtypes: opts.dtypes ?? ["F32", "F64"],
    shapeRule: opts.shapeRule,
    override: opts.override,
    referenceFn: opts.referenceFn ?? (fn as (...args: unknown[]) => unknown),
    body: () => bodyExpr,
  });
  spec._meta = { kind: "elementwise" };
  return spec;
}

// --- Runtime helper stubs for authoring typed TS functions passed to `fromJs` ---
// Users can import these in TypeScript files so their functions type-check cleanly
// under `strict: true` (and can even be executed directly in JS for elementwise ops).

export function sum(x: number, _axis?: number | null, _keepdims?: boolean): number { return x; }
export function mean(x: number, _axis?: number | null, _keepdims?: boolean): number { return x; }
export function prod(x: number, _axis?: number | null, _keepdims?: boolean): number { return x; }
export function reduceMax(x: number, _axis?: number | null, _keepdims?: boolean): number { return x; }
export function reduceMin(x: number, _axis?: number | null, _keepdims?: boolean): number { return x; }
export function cumsum(x: number, _axis?: number): number { return x; }
export function cumprod(x: number, _axis?: number): number { return x; }
export function matmul(a: number, b: number): number { return a * b; }
export function clip(x: number, lo: number, hi: number): number { return Math.min(Math.max(x, lo), hi); }
export function whereJs(cond: boolean | number, a: number, b: number): number { return cond ? a : b; }
export function sigmoidJs(x: number): number { return 1.0 / (1.0 + Math.exp(-x)); }

export { Bundle, coerceExpr };
