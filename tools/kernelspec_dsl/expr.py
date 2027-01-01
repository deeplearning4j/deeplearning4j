# Copyright (c) Eclipse Deeplearning4j
# SPDX-License-Identifier: Apache-2.0
"""Symbolic ExprGraph DSL with transparent NumPy __array_ufunc__ / __array_function__ tracing
and automatic CSE ('let' DAG hoisting) emitting libnd4j KernelSpec JSON v1."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

try:
    import numpy as _np
except ImportError:  # pragma: no cover - works without NumPy installed
    _np = None

Numeric = Union[int, float]
ExprLike = Union["Expr", Numeric]


def _coerce(value: ExprLike) -> "Expr":
    if isinstance(value, Expr):
        return value
    if isinstance(value, bool):
        return const(1.0 if value else 0.0)
    if isinstance(value, (int, float)):
        return const(float(value))
    if _np is not None and isinstance(value, _np.generic):
        return const(float(value))
    raise TypeError(f"Unsupported operand type for KernelSpec Expr: {type(value).__name__}")


def _unary_op(op: str, a: ExprLike) -> "Expr":
    return Expr("op", op=op, args=(_coerce(a),))


def _binary_op(op: str, a: ExprLike, b: ExprLike) -> "Expr":
    return Expr("op", op=op, args=(_coerce(a), _coerce(b)))


def _ternary_op(op: str, a: ExprLike, b: ExprLike, c: ExprLike) -> "Expr":
    return Expr("op", op=op, args=(_coerce(a), _coerce(b), _coerce(c)))


# NumPy ufunc name -> (arity, KernelSpec ExprOp name)
_NUMPY_UFUNC_MAP: Dict[str, Tuple[int, str]] = {
    "negative": (1, "NEG"),
    "absolute": (1, "ABS"),
    "fabs": (1, "ABS"),
    "exp": (1, "EXP"),
    "expm1": (1, "EXPM1"),
    "log": (1, "LOG"),
    "log1p": (1, "LOG1P"),
    "log2": (1, "LOG2"),
    "log10": (1, "LOG10"),
    "sqrt": (1, "SQRT"),
    "tanh": (1, "TANH"),
    "sin": (1, "SIN"),
    "cos": (1, "COS"),
    "tan": (1, "TAN"),
    "sinh": (1, "SINH"),
    "cosh": (1, "COSH"),
    "arcsin": (1, "ASIN"),
    "arccos": (1, "ACOS"),
    "arctan": (1, "ATAN"),
    "arcsinh": (1, "ASINH"),
    "arccosh": (1, "ACOSH"),
    "arctanh": (1, "ATANH"),
    "floor": (1, "FLOOR"),
    "ceil": (1, "CEIL"),
    "rint": (1, "RINT"),
    "trunc": (1, "TRUNC"),
    "logical_not": (1, "NOT"),
    "invert": (1, "BIT_NOT"),
    "bitwise_not": (1, "BIT_NOT"),
    "add": (2, "ADD"),
    "subtract": (2, "SUB"),
    "multiply": (2, "MUL"),
    "true_divide": (2, "DIV"),
    "divide": (2, "DIV"),
    "power": (2, "POW"),
    "float_power": (2, "POW"),
    "minimum": (2, "MIN"),
    "fmin": (2, "MIN"),
    "maximum": (2, "MAX"),
    "fmax": (2, "MAX"),
    "arctan2": (2, "ATAN2"),
    "fmod": (2, "FMOD"),
    "remainder": (2, "REMAINDER"),
    "less": (2, "CMP_LT"),
    "less_equal": (2, "CMP_LE"),
    "greater": (2, "CMP_GT"),
    "greater_equal": (2, "CMP_GE"),
    "equal": (2, "CMP_EQ"),
    "not_equal": (2, "CMP_NE"),
    "logical_and": (2, "AND"),
    "logical_or": (2, "OR"),
    "bitwise_and": (2, "BIT_AND"),
    "bitwise_or": (2, "BIT_OR"),
    "bitwise_xor": (2, "BIT_XOR"),
    "left_shift": (2, "SHL"),
    "right_shift": (2, "SHR"),
}


class Expr:
    """Immutable symbolic node of a KernelSpec ExprGraph that intercepts Python & NumPy math."""

    __array_priority__ = 1000.0

    def __init__(
        self,
        kind: str,
        *,
        op: Optional[str] = None,
        args: Tuple["Expr", ...] = (),
        payload: Optional[Dict[str, Any]] = None,
        compute_type: Optional[str] = None,
        no_contraction: bool = False,
    ) -> None:
        self.kind = kind
        self.op = op
        self.args = args
        self.payload = dict(payload) if payload else {}
        self.compute_type = compute_type
        self.no_contraction = no_contraction

    # --- Python arithmetic & comparison operators ---
    def __add__(self, other: ExprLike) -> "Expr":
        return _binary_op("ADD", self, other)

    def __radd__(self, other: ExprLike) -> "Expr":
        return _binary_op("ADD", other, self)

    def __sub__(self, other: ExprLike) -> "Expr":
        return _binary_op("SUB", self, other)

    def __rsub__(self, other: ExprLike) -> "Expr":
        return _binary_op("SUB", other, self)

    def __mul__(self, other: ExprLike) -> "Expr":
        return _binary_op("MUL", self, other)

    def __rmul__(self, other: ExprLike) -> "Expr":
        return _binary_op("MUL", other, self)

    def __truediv__(self, other: ExprLike) -> "Expr":
        return _binary_op("DIV", self, other)

    def __rtruediv__(self, other: ExprLike) -> "Expr":
        return _binary_op("DIV", other, self)

    def __floordiv__(self, other: ExprLike) -> "Expr":
        return _unary_op("FLOOR", _binary_op("DIV", self, other))

    def __rfloordiv__(self, other: ExprLike) -> "Expr":
        return _unary_op("FLOOR", _binary_op("DIV", other, self))

    def __pow__(self, other: ExprLike) -> "Expr":
        return _binary_op("POW", self, other)

    def __rpow__(self, other: ExprLike) -> "Expr":
        return _binary_op("POW", other, self)

    def __mod__(self, other: ExprLike) -> "Expr":
        return _binary_op("FMOD", self, other)

    def __rmod__(self, other: ExprLike) -> "Expr":
        return _binary_op("FMOD", other, self)

    def __neg__(self) -> "Expr":
        return _unary_op("NEG", self)

    def __pos__(self) -> "Expr":
        return self

    def __abs__(self) -> "Expr":
        return _unary_op("ABS", self)

    def __lt__(self, other: ExprLike) -> "Expr":
        return _binary_op("CMP_LT", self, other)

    def __le__(self, other: ExprLike) -> "Expr":
        return _binary_op("CMP_LE", self, other)

    def __gt__(self, other: ExprLike) -> "Expr":
        return _binary_op("CMP_GT", self, other)

    def __ge__(self, other: ExprLike) -> "Expr":
        return _binary_op("CMP_GE", self, other)

    def eq(self, other: ExprLike) -> "Expr":
        return _binary_op("CMP_EQ", self, other)

    def ne(self, other: ExprLike) -> "Expr":
        return _binary_op("CMP_NE", self, other)

    def __and__(self, other: ExprLike) -> "Expr":
        return _binary_op("BIT_AND", self, other)

    def __or__(self, other: ExprLike) -> "Expr":
        return _binary_op("BIT_OR", self, other)

    def __xor__(self, other: ExprLike) -> "Expr":
        return _binary_op("BIT_XOR", self, other)

    def __invert__(self) -> "Expr":
        return _unary_op("BIT_NOT", self)

    def __lshift__(self, other: ExprLike) -> "Expr":
        return _binary_op("SHL", self, other)

    def __rshift__(self, other: ExprLike) -> "Expr":
        return _binary_op("SHR", self, other)

    # --- NumPy ufunc & function interception ---
    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        if method != "__call__":
            return NotImplemented
        if kwargs.get("out") is not None or kwargs.get("where") is not None:
            raise ValueError(f"KernelSpec Expr does not support ufunc kwargs out=/where= on {ufunc.__name__}")
        name = ufunc.__name__
        if name == "positive":
            return _coerce(inputs[0])
        if name == "square":
            x = _coerce(inputs[0])
            return x * x
        if name == "reciprocal":
            return const(1.0) / _coerce(inputs[0])
        if name == "sign":
            x = _coerce(inputs[0])
            return select(x > 0.0, const(1.0), select(x < 0.0, const(-1.0), select(x.eq(0.0), const(0.0), x)))
        if name == "exp2":
            return _binary_op("POW", const(2.0), inputs[0])
        if name == "cbrt":
            x = _coerce(inputs[0])
            return select(x < 0.0, -_binary_op("POW", -x, const(1.0 / 3.0)), _binary_op("POW", x, const(1.0 / 3.0)))
        if name == "hypot":
            a, b = _coerce(inputs[0]), _coerce(inputs[1])
            return _unary_op("SQRT", a * a + b * b)
        if name == "logaddexp":
            a, b = _coerce(inputs[0]), _coerce(inputs[1])
            m = _binary_op("MAX", a, b)
            return m + _unary_op("LOG1P", _unary_op("EXP", -_unary_op("ABS", a - b)))
        if name == "logaddexp2":
            a, b = _coerce(inputs[0]), _coerce(inputs[1])
            m = _binary_op("MAX", a, b)
            return m + _unary_op("LOG2", const(1.0) + _binary_op("POW", const(2.0), -_unary_op("ABS", a - b)))
        if name == "heaviside":
            x, h0 = _coerce(inputs[0]), _coerce(inputs[1])
            return select(x < 0.0, const(0.0), select(x > 0.0, const(1.0), h0))
        if name == "copysign":
            a, b = _coerce(inputs[0]), _coerce(inputs[1])
            return select(b < 0.0, -_unary_op("ABS", a), _unary_op("ABS", a))
        if name == "floor_divide":
            return _unary_op("FLOOR", _binary_op("DIV", inputs[0], inputs[1]))
        if name == "mod":
            a, b = _coerce(inputs[0]), _coerce(inputs[1])
            return a - _unary_op("FLOOR", a / b) * b
        if name == "isnan":
            x = _coerce(inputs[0])
            return x.ne(x)
        if name == "isfinite":
            x = _coerce(inputs[0])
            return (x - x).eq(0.0)
        if name == "isinf":
            x = _coerce(inputs[0])
            return logical_and(logical_not(x.ne(x)), (x - x).ne(0.0))
        if name == "signbit":
            return _coerce(inputs[0]) < 0.0
        if name in ("degrees", "rad2deg"):
            return _coerce(inputs[0]) * const(180.0 / math.pi)
        if name in ("radians", "deg2rad"):
            return _coerce(inputs[0]) * const(math.pi / 180.0)
        if name not in _NUMPY_UFUNC_MAP:
            raise NotImplementedError(f"NumPy ufunc '{name}' has no KernelSpec ExprOp lowering yet")
        arity, expr_op = _NUMPY_UFUNC_MAP[name]
        if len(inputs) != arity:
            raise ValueError(f"Expected {arity} inputs for {name}, got {len(inputs)}")
        if arity == 1:
            return _unary_op(expr_op, inputs[0])
        return _binary_op(expr_op, inputs[0], inputs[1])

    def __array_function__(self, func: Any, types: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        fname = func.__name__
        if fname == "where":
            if len(args) != 3:
                raise ValueError("np.where requires 3 arguments (cond, x, y) inside KernelSpec Expr")
            return select(args[0], args[1], args[2])
        if fname == "clip":
            x = _coerce(args[0])
            lo = args[1] if len(args) > 1 else kwargs.get("a_min")
            hi = args[2] if len(args) > 2 else kwargs.get("a_max")
            res = x
            if lo is not None:
                res = _binary_op("MAX", res, lo)
            if hi is not None:
                res = _binary_op("MIN", res, hi)
            return res
        if fname in ("round", "around"):
            if len(args) > 1 and args[1] != 0:
                raise ValueError("np.round with decimals != 0 is not directly supported; scale explicitly")
            return _unary_op("RINT", args[0])
        if fname == "abs":
            return _unary_op("ABS", args[0])
        if fname == "sinc":
            x = _coerce(args[0])
            px = x * const(math.pi)
            return select(x.eq(0.0), const(1.0), _unary_op("SIN", px) / px)
        if fname == "nan_to_num":
            x = _coerce(args[0])
            nan_val = const(float(kwargs.get("nan", 0.0)))
            posinf_val = const(float(kwargs.get("posinf", 3.4028235e38)))
            neginf_val = const(float(kwargs.get("neginf", -3.4028235e38)))
            is_nan = x.ne(x)
            is_inf = logical_and(logical_not(is_nan), (x - x).ne(0.0))
            return select(is_nan, nan_val, select(is_inf, select(x > 0.0, posinf_val, neginf_val), x))
        if fname == "select":
            condlist, choicelist = args[0], args[1]
            default = _coerce(args[2] if len(args) > 2 else kwargs.get("default", 0.0))
            res = default
            for c, ch in reversed(list(zip(condlist, choicelist))):
                res = select(c, ch, res)
            return res
        raise NotImplementedError(f"NumPy function 'np.{fname}' is not supported inside scalar Expr tracing")

    # --- DAG serialization with automatic CSE ('let' hoisting) ---
    def to_json(self, extra_outputs: Sequence["Expr"] = ()) -> Dict[str, Any]:
        """Serialize this Expr (and optional extra_outputs) to KernelSpec ExprGraph JSON."""
        counts: Dict[int, int] = {}
        order: List[Expr] = []

        def visit(node: Expr) -> None:
            nid = id(node)
            counts[nid] = counts.get(nid, 0) + 1
            if counts[nid] > 1:
                return
            for child in node.args:
                visit(child)
            if node.kind == "bounded_loop":
                for init_e in node.payload["initial"]:
                    visit(init_e)
            elif node.kind == "loop_result":
                visit(node.payload["loop"])
            elif node.kind == "input_gather":
                for c in node.payload["coords"]:
                    visit(c)
            elif node.kind == "input_last_axis_at":
                visit(node.payload["coord"])
            order.append(node)

        visit(self)
        for eo in extra_outputs:
            visit(eo)

        # Hoist any non-trivial node referenced > 1 time (or any BOUNDED_LOOP) into `let`.
        let_names: Dict[int, str] = {}
        let_defs: Dict[str, Any] = {}

        def is_trivial_leaf(n: Expr) -> bool:
            return n.kind in ("input", "scalar", "const") and n.compute_type is None and not n.no_contraction

        def emit_raw(node: Expr, allow_ref: bool = True) -> Dict[str, Any]:
            nid = id(node)
            if allow_ref and nid in let_names:
                return {"ref": let_names[nid]}

            obj: Dict[str, Any]
            if node.kind == "input":
                obj = {"input": node.payload["index"]}
            elif node.kind == "scalar":
                obj = {"scalar": node.payload["index"]}
            elif node.kind == "const":
                obj = {"const": node.payload["value"]}
                if node.payload.get("positionCarrierConst"):
                    obj["positionCarrierConst"] = True
                if node.payload.get("computeCastConst"):
                    obj["computeCastConst"] = True
            elif node.kind == "position_word":
                obj = {"positionWord": node.payload["word"]}
            elif node.kind == "output_coord":
                obj = {"outputCoord": node.payload["axis"]}
            elif node.kind == "output_extent":
                obj = {"outputExtent": node.payload["axis"]}
            elif node.kind == "reduce_position":
                obj = {"reducePosition": True}
            elif node.kind == "loop_carried":
                obj = {"loopCarried": node.payload["slot"]}
                if node.payload.get("isBoolean"):
                    obj["isBoolean"] = True
            elif node.kind == "input_shifted":
                obj = {"inputShifted": {"input": node.payload["input"], "offset": node.payload["offset"]}}
            elif node.kind == "input_extent":
                ie: Dict[str, Any] = {"input": node.payload["input"]}
                if "selector" in node.payload:
                    ie["selector"] = node.payload["selector"]
                else:
                    ie["axis"] = node.payload["axis"]
                obj = {"inputExtent": ie}
            elif node.kind == "arg_param":
                obj = {"argParam": {"source": node.payload["source"], "index": node.payload["index"]}}
            elif node.kind == "convert":
                obj = {"op": "CONVERT", "to": node.payload["to"], "args": [emit_raw(node.args[0])]}
            elif node.kind == "bitcast":
                obj = {"op": "BITCAST", "to": node.payload["to"], "args": [emit_raw(node.args[0])]}
            elif node.kind == "scalar_integral":
                obj = {"scalarIntegral": node.payload["index"]}
            elif node.kind == "input_last_axis_at":
                obj = {
                    "op": "INPUT_LAST_AXIS_AT",
                    "input": node.payload["input"],
                    "coord": emit_raw(node.payload["coord"]),
                }
            elif node.kind == "input_gather":
                obj = {
                    "op": "INPUT_GATHER",
                    "input": node.payload["input"],
                    "coords": [emit_raw(c) for c in node.payload["coords"]],
                }
            elif node.kind == "bounded_loop":
                body_root: Expr = node.payload["body_root"]
                body_extra: Sequence[Expr] = node.payload["body_extra"]
                obj = {
                    "op": "BOUNDED_LOOP",
                    "cap": node.payload["cap"],
                    "initial": [emit_raw(ie) for ie in node.payload["initial"]],
                    "body": body_root.to_json(body_extra),
                }
            elif node.kind == "loop_result":
                obj = {
                    "op": "LOOP_RESULT",
                    "loop": emit_raw(node.payload["loop"]),
                    "slot": node.payload["slot"],
                }
            elif node.kind == "op":
                obj = {"op": node.op, "args": [emit_raw(a) for a in node.args]}
            else:
                raise ValueError(f"Unknown Expr kind: {node.kind}")

            if node.compute_type is not None:
                obj["computeType"] = node.compute_type
            if node.no_contraction:
                obj["noContraction"] = True
            return obj

        for node in order:
            nid = id(node)
            if node.kind == "bounded_loop" or (counts[nid] > 1 and not is_trivial_leaf(node)):
                var_name = f"v{len(let_defs)}"
                let_defs[var_name] = emit_raw(node, allow_ref=False)
                let_names[nid] = var_name

        root_json = emit_raw(self)
        if not let_defs and not extra_outputs:
            return root_json
        graph_obj: Dict[str, Any] = {}
        if let_defs:
            graph_obj["let"] = let_defs
        graph_obj["root"] = root_json
        if extra_outputs:
            graph_obj["extraOutputs"] = [emit_raw(eo) for eo in extra_outputs]
        return graph_obj


# --- Constructor helpers ---
def input_var(index: int) -> Expr:
    return Expr("input", payload={"index": int(index)})


def scalar_param(index: int) -> Expr:
    return Expr("scalar", payload={"index": int(index)})


def const(value: Numeric, *, position_carrier: bool = False, compute_cast: bool = False) -> Expr:
    return Expr(
        "const",
        payload={
            "value": float(value),
            "positionCarrierConst": position_carrier,
            "computeCastConst": compute_cast,
        },
    )


def storage_round(x: ExprLike) -> Expr:
    return _unary_op("STORAGE_ROUND", x)


def fma(a: ExprLike, b: ExprLike, c: ExprLike) -> Expr:
    return _ternary_op("FMA", a, b, c)


def select(cond: ExprLike, when_true: ExprLike, when_false: ExprLike) -> Expr:
    return _ternary_op("SELECT", cond, when_true, when_false)


where = select


def eq(a: ExprLike, b: ExprLike) -> Expr:
    return _binary_op("CMP_EQ", a, b)


def ne(a: ExprLike, b: ExprLike) -> Expr:
    return _binary_op("CMP_NE", a, b)


def logical_and(a: ExprLike, b: ExprLike) -> Expr:
    return _binary_op("AND", a, b)


def logical_or(a: ExprLike, b: ExprLike) -> Expr:
    return _binary_op("OR", a, b)


def logical_not(a: ExprLike) -> Expr:
    return _unary_op("NOT", a)


def erf(x: ExprLike) -> Expr:
    return _unary_op("ERF", x)


def erfc(x: ExprLike) -> Expr:
    return _unary_op("ERFC", x)


def lgamma(x: ExprLike) -> Expr:
    return _unary_op("LGAMMA", x)


def digamma(x: ExprLike) -> Expr:
    return _unary_op("DIGAMMA", x)


def polygamma(n: ExprLike, x: ExprLike) -> Expr:
    return _binary_op("POLYGAMMA", n, x)


def igamma(a: ExprLike, x: ExprLike) -> Expr:
    return _binary_op("IGAMMA", a, x)


def igammac(a: ExprLike, x: ExprLike) -> Expr:
    return _binary_op("IGAMMAC", a, x)


def rotl(a: ExprLike, n: ExprLike) -> Expr:
    return _binary_op("ROTL", a, n)


def rotr(a: ExprLike, n: ExprLike) -> Expr:
    return _binary_op("ROTR", a, n)


def mul_hi(a: ExprLike, b: ExprLike) -> Expr:
    return _binary_op("MUL_HI", a, b)


def truth(x: ExprLike) -> Expr:
    return _unary_op("TRUTH", x)


def exp_scaled(x: ExprLike, scale: ExprLike) -> Expr:
    return _binary_op("EXP_SCALED", x, scale)


def fast_exp(x: ExprLike) -> Expr:
    return _unary_op("FAST_EXP", x)


def fast_exp_approx(x: ExprLike) -> Expr:
    return _unary_op("FAST_EXP_APPROX", x)


def sqrt_seed(x: ExprLike) -> Expr:
    return _unary_op("SQRT_SEED", x)


def round_ties_away(x: ExprLike) -> Expr:
    return _unary_op("ROUND", x)


def rint(x: ExprLike) -> Expr:
    return _unary_op("RINT", x)


def bitcast(x: ExprLike, to_dtype: str) -> Expr:
    return Expr("bitcast", args=(_coerce(x),), payload={"to": to_dtype})


def scalar_integral(index: int) -> Expr:
    return Expr("scalar_integral", payload={"index": int(index)})


def words_to_64(lo: ExprLike, hi: ExprLike) -> Expr:
    return _binary_op("WORDS_TO_64", lo, hi)


def high_word_64(x: ExprLike) -> Expr:
    return _unary_op("HIGH_WORD_64", x)


def sigmoid(x: ExprLike) -> Expr:
    xv = _coerce(x)
    return const(1.0) / (const(1.0) + _unary_op("EXP", -xv))


def convert(x: ExprLike, to_dtype: str) -> Expr:
    return Expr("convert", args=(_coerce(x),), payload={"to": to_dtype})


def position_word(word: int) -> Expr:
    return Expr("position_word", payload={"word": int(word)})


def output_coord(axis: int) -> Expr:
    return Expr("output_coord", payload={"axis": int(axis)})


def output_extent(axis: int) -> Expr:
    return Expr("output_extent", payload={"axis": int(axis)})


def reduce_position() -> Expr:
    return Expr("reduce_position")


def input_shifted(input_index: int, offset: int) -> Expr:
    return Expr("input_shifted", payload={"input": int(input_index), "offset": int(offset)})


def input_extent(input_index: int, axis: Optional[int] = None, *, selector: Optional[str] = None) -> Expr:
    payload: Dict[str, Any] = {"input": int(input_index)}
    if selector is not None:
        payload["selector"] = selector
    elif axis is not None:
        payload["axis"] = int(axis)
    else:
        raise ValueError("input_extent requires either axis= or selector='NUMEL'|'RANK'")
    return Expr("input_extent", payload=payload)


def arg_param(source: str, index: int) -> Expr:
    return Expr("arg_param", payload={"source": source, "index": int(index)})


def input_last_axis_at(input_index: int, coord: ExprLike) -> Expr:
    return Expr("input_last_axis_at", payload={"input": int(input_index), "coord": _coerce(coord)})


def input_gather(input_index: int, coords: Sequence[ExprLike]) -> Expr:
    return Expr("input_gather", payload={"input": int(input_index), "coords": tuple(_coerce(c) for c in coords)})


def loop_carried(slot: int, *, is_boolean: bool = False) -> Expr:
    return Expr("loop_carried", payload={"slot": int(slot), "isBoolean": bool(is_boolean)})


def bounded_loop(
    cap: int,
    initial: Sequence[ExprLike],
    body_fn: Callable[..., Sequence[Expr]],
    *,
    boolean_slots: Sequence[int] = (),
) -> Expr:
    init_exprs = tuple(_coerce(v) for v in initial)
    bool_set = set(boolean_slots)
    carried = [loop_carried(i, is_boolean=(i in bool_set)) for i in range(len(init_exprs))]
    outs = list(body_fn(*carried))
    if len(outs) != len(init_exprs) + 1:
        raise ValueError(
            f"bounded_loop body must return {len(init_exprs) + 1} expressions "
            f"(next values for {len(init_exprs)} carried slots + boolean continue condition)"
        )
    return Expr(
        "bounded_loop",
        payload={
            "cap": int(cap),
            "initial": init_exprs,
            "body_root": _coerce(outs[0]),
            "body_extra": tuple(_coerce(e) for e in outs[1:]),
        },
    )


def loop_result(loop_expr: Expr, slot: int) -> Expr:
    return Expr("loop_result", payload={"loop": loop_expr, "slot": int(slot)})


def no_contraction(x: Expr) -> Expr:
    return Expr(
        x.kind,
        op=x.op,
        args=x.args,
        payload=x.payload,
        compute_type=x.compute_type,
        no_contraction=True,
    )


def in_compute_type(x: Expr, dtype: str) -> Expr:
    return Expr(
        x.kind,
        op=x.op,
        args=x.args,
        payload=x.payload,
        compute_type=dtype,
        no_contraction=x.no_contraction,
    )
