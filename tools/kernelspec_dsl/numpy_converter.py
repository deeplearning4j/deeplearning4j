# Copyright (c) Eclipse Deeplearning4j
# SPDX-License-Identifier: Apache-2.0
"""Convert plain Python / NumPy functions directly into KernelSpec SideLoader JSON v1 ops.

Supports:
  1. Elementwise NumPy functions (ufuncs, np.where, np.clip, Python ternary `a if c else b`,
     `==`/`!=`/`and`/`or`/`not` rewritten safely via AST transform).
  2. Reduction NumPy functions (`np.sum`, `np.prod`, `np.mean`, `np.max`, `np.min` with
     arbitrary pre-reduction elementwise maps and post-reduction finalize expressions, e.g.
     `np.sqrt(np.mean(x * x, axis=axis))`).
  3. Composite NumPy matmul functions (`x @ w`, `np.matmul(x, w)` composed with `+`/`-`/`*`/`/`
     and registered row ops) lowered to `RowGraph`.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

from .builder import (
    NormPass,
    ScalarSpec,
    _normalize_override,
    composite_kernel,
    elementwise_kernel,
    last_axis_halves_kernel,
    norm_kernel,
    reduction_kernel,
    scan_kernel,
)
from .expr import (
    Expr,
    _coerce,
    const,
    eq,
    input_var,
    logical_and,
    logical_not,
    logical_or,
    ne,
    scalar_param,
    select,
    storage_round,
)


class _ExprAstRewriter(ast.NodeTransformer):
    """Rewrites Python control/equality syntax into KernelSpec Expr helper calls so plain Python
    ternary/equality/boolean expressions trace cleanly without invoking Python bool()."""

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        self.generic_visit(node)
        return ast.Call(
            func=ast.Name(id="__ks_select", ctx=ast.Load()),
            args=[node.test, node.body, node.orelse],
            keywords=[],
        )

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if len(node.ops) == 1:
            op = node.ops[0]
            if isinstance(op, ast.Eq):
                return ast.Call(
                    func=ast.Name(id="__ks_eq", ctx=ast.Load()),
                    args=[node.left, node.comparators[0]],
                    keywords=[],
                )
            if isinstance(op, ast.NotEq):
                return ast.Call(
                    func=ast.Name(id="__ks_ne", ctx=ast.Load()),
                    args=[node.left, node.comparators[0]],
                    keywords=[],
                )
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        helper = "__ks_and" if isinstance(node.op, ast.And) else "__ks_or"
        cur = node.values[0]
        for nxt in node.values[1:]:
            cur = ast.Call(func=ast.Name(id=helper, ctx=ast.Load()), args=[cur, nxt], keywords=[])
        return cur

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Not):
            return ast.Call(
                func=ast.Name(id="__ks_not", ctx=ast.Load()),
                args=[node.operand],
                keywords=[],
            )
        return node


def _rewrite_function_ast(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Return a copy of `fn` with ternary/eq/ne/and/or/not rewritten to symbolic Expr helpers."""
    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        return fn
    tree = ast.parse(src)
    # Strip decorators so compiling the AST defines the raw function without re-running decorators.
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    rewritten = _ExprAstRewriter().visit(tree)
    ast.fix_missing_locations(rewritten)

    ns: Dict[str, Any] = dict(fn.__globals__)
    if fn.__closure__:
        for cell_name, cell in zip(fn.__code__.co_freevars, fn.__closure__):
            ns[cell_name] = cell.cell_contents
    ns.update(
        {
            "__ks_select": select,
            "__ks_eq": eq,
            "__ks_ne": ne,
            "__ks_and": logical_and,
            "__ks_or": logical_or,
            "__ks_not": logical_not,
        }
    )
    code = compile(rewritten, filename=inspect.getsourcefile(fn) or "<kernelspec_dsl>", mode="exec")
    exec(code, ns)
    return ns[fn.__name__]


class _ReducedExpr(Expr):
    """Sentinel Expr returned when a traced NumPy reduction (np.sum/mean/max/min/prod) executes."""

    def __init__(
        self,
        *,
        monoid: str,
        init_expr: Expr,
        combine_expr: Expr,
        post_reduce_expr: Expr,
        uses_count: bool = False,
    ) -> None:
        super().__init__("input", payload={"index": 0})
        self._red_monoid = monoid
        self._red_init = init_expr
        self._red_combine = combine_expr
        self._red_post = post_reduce_expr
        self._red_uses_count = uses_count


class _ReductionCapture:
    """Captures a single NumPy reduction call (`np.sum`, `np.mean`, `np.prod`, `np.max`, `np.min`)
    inside a traced function and returns a symbolic finalize placeholder (`input(0)` or `input(0)/input(1)`)."""

    def __init__(self) -> None:
        self.captured: Optional[Tuple[str, Expr, Expr, Expr]] = None

    def make_proxy_input(self, idx: int) -> "_ReduceTraceExpr":
        return _ReduceTraceExpr(self, "input", payload={"index": idx})


class _ReduceTraceExpr(Expr):
    """Expr subclass that also intercepts NumPy reduction functions (`np.sum`, `np.mean`, etc.)."""

    def __init__(self, capture: _ReductionCapture, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._capture = capture

    def _wrap(self, res: Any) -> Any:
        if isinstance(res, _ReduceTraceExpr):
            return res
        if isinstance(res, Expr):
            return _ReduceTraceExpr(
                self._capture,
                res.kind,
                op=res.op,
                args=res.args,
                payload=res.payload,
                compute_type=res.compute_type,
                no_contraction=res.no_contraction,
            )
        return res

    def __add__(self, other: Any) -> Any: return self._wrap(super().__add__(other))
    def __radd__(self, other: Any) -> Any: return self._wrap(super().__radd__(other))
    def __sub__(self, other: Any) -> Any: return self._wrap(super().__sub__(other))
    def __rsub__(self, other: Any) -> Any: return self._wrap(super().__rsub__(other))
    def __mul__(self, other: Any) -> Any: return self._wrap(super().__mul__(other))
    def __rmul__(self, other: Any) -> Any: return self._wrap(super().__rmul__(other))
    def __truediv__(self, other: Any) -> Any: return self._wrap(super().__truediv__(other))
    def __rtruediv__(self, other: Any) -> Any: return self._wrap(super().__rtruediv__(other))
    def __pow__(self, other: Any) -> Any: return self._wrap(super().__pow__(other))
    def __rpow__(self, other: Any) -> Any: return self._wrap(super().__rpow__(other))
    def __neg__(self) -> Any: return self._wrap(super().__neg__())
    def __abs__(self) -> Any: return self._wrap(super().__abs__())

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        return self._wrap(super().__array_ufunc__(ufunc, method, *inputs, **kwargs))

    def __array_function__(self, func: Any, types: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        fname = func.__name__
        if fname in ("sum", "prod", "mean", "max", "amax", "min", "amin"):
            if self._capture.captured is not None:
                raise NotImplementedError(
                    "Multiple reductions in one function require @norm_kernel or @composite_kernel"
                )
            mapped: Expr = _coerce(args[0])
            # Remap mapped's input(0) -> input(1) (the element stream inside combine(acc=input(0), elem=input(1))).
            elem_mapped = _remap_inputs(mapped, {0: input_var(1)})
            acc = input_var(0)
            count = input_var(1)

            if fname == "sum":
                init_e = const(0.0)
                comb_e = acc + elem_mapped
                placeholder = acc
            elif fname == "mean":
                init_e = const(0.0)
                comb_e = acc + elem_mapped
                placeholder = acc / count
            elif fname == "prod":
                init_e = const(1.0)
                comb_e = acc * elem_mapped
                placeholder = acc
            elif fname in ("max", "amax"):
                init_e = const(float("-inf"))
                comb_e = Expr("op", op="MAX", args=(acc, elem_mapped))
                placeholder = acc
            else:  # min / amin
                init_e = const(float("inf"))
                comb_e = Expr("op", op="MIN", args=(acc, elem_mapped))
                placeholder = acc

            self._capture.captured = (fname, init_e, comb_e, placeholder)
            return placeholder
        return self._wrap(super().__array_function__(func, types, args, kwargs))


def _remap_inputs(node: Expr, mapping: Dict[int, Expr]) -> Expr:
    if node.kind == "input" and node.payload["index"] in mapping:
        return mapping[node.payload["index"]]
    new_args = tuple(_remap_inputs(a, mapping) for a in node.args)
    return Expr(
        node.kind,
        op=node.op,
        args=new_args,
        payload=node.payload,
        compute_type=node.compute_type,
        no_contraction=node.no_contraction,
    )


def _uses_matmul(fn: Callable[..., Any]) -> bool:
    try:
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
    except (OSError, TypeError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.MatMult):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "matmul":
            return True
    return False


def _detect_scan_monoid(fn: Callable[..., Any]) -> Optional[str]:
    try:
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
    except (OSError, TypeError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "cumsum":
                return "ADD"
            if node.func.attr == "cumprod":
                return "MUL"
    return None


def _uses_reduction(fn: Callable[..., Any]) -> bool:
    try:
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
    except (OSError, TypeError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("sum", "prod", "mean", "var", "std", "max", "amax", "min", "amin"):
                return True
    return False


class _NormCapture:
    """Traces a NumPy normalization function containing 1+ row reductions + elementwise epilogue."""

    def __init__(self) -> None:
        self.passes: List[NormPass] = []

    def make_proxy(self, index: int) -> "_NormProxyExpr":
        return _NormProxyExpr(self, input_var(index))


class _NormProxyExpr(Expr):
    def __init__(self, capture: _NormCapture, inner: Expr) -> None:
        super().__init__(
            inner.kind,
            op=inner.op,
            args=inner.args,
            payload=inner.payload,
            compute_type=inner.compute_type,
            no_contraction=inner.no_contraction,
        )
        self._capture = capture

    def _wrap(self, res: Any) -> Any:
        return _NormProxyExpr(self._capture, res) if isinstance(res, Expr) else res

    def __add__(self, other: Any) -> Any: return self._wrap(super().__add__(other))
    def __radd__(self, other: Any) -> Any: return self._wrap(super().__radd__(other))
    def __sub__(self, other: Any) -> Any: return self._wrap(super().__sub__(other))
    def __rsub__(self, other: Any) -> Any: return self._wrap(super().__rsub__(other))
    def __mul__(self, other: Any) -> Any: return self._wrap(super().__mul__(other))
    def __rmul__(self, other: Any) -> Any: return self._wrap(super().__rmul__(other))
    def __truediv__(self, other: Any) -> Any: return self._wrap(super().__truediv__(other))
    def __rtruediv__(self, other: Any) -> Any: return self._wrap(super().__rtruediv__(other))
    def __pow__(self, other: Any) -> Any: return self._wrap(super().__pow__(other))
    def __neg__(self) -> Any: return self._wrap(super().__neg__())
    def __abs__(self) -> Any: return self._wrap(super().__abs__())

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        return self._wrap(super().__array_ufunc__(ufunc, method, *inputs, **kwargs))

    def _add_pass(self, monoid: str, map_expr: Expr, finalize_expr: Optional[Expr] = None) -> "_NormProxyExpr":
        slot_index = 1 + len(self._capture.passes)
        self._capture.passes.append(NormPass(monoid, map_expr=map_expr, finalize_expr=finalize_expr))
        return _NormProxyExpr(self._capture, input_var(slot_index))

    def __array_function__(self, func: Any, types: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        fname = func.__name__
        if fname == "sum":
            return self._add_pass("SUM", _coerce(args[0]))
        if fname == "mean":
            return self._add_pass("SUM", _coerce(args[0]), input_var(0) / input_var(1))
        if fname in ("max", "amax"):
            return self._add_pass("MAX", _coerce(args[0]))
        if fname in ("min", "amin"):
            return self._add_pass("MIN", _coerce(args[0]))
        if fname == "var":
            x_expr = _coerce(args[0])
            mean_ref = self._add_pass("SUM", x_expr, input_var(0) / input_var(1))
            diff = x_expr - mean_ref
            return self._add_pass("SUM", diff * diff, input_var(0) / input_var(1))
        if fname == "std":
            x_expr = _coerce(args[0])
            mean_ref = self._add_pass("SUM", x_expr, input_var(0) / input_var(1))
            diff = x_expr - mean_ref
            var_ref = self._add_pass("SUM", diff * diff, input_var(0) / input_var(1))
            return self._wrap(Expr("op", op="SQRT", args=(var_ref,)))
        return self._wrap(super().__array_function__(func, types, args, kwargs))


def _uses_norm_pattern(fn: Callable[..., Any]) -> bool:
    """Heuristic: a function using keepdims=True reductions combined with tensor inputs is a Norm."""
    try:
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
    except (OSError, TypeError):
        return False
    has_keepdims_true = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("sum", "mean", "var", "std", "max", "amax", "min", "amin"):
                for kw in node.keywords:
                    if kw.arg == "keepdims" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        has_keepdims_true = True
    return has_keepdims_true


def from_numpy(
    fn: Callable[..., Any],
    *,
    name: Optional[str] = None,
    dtypes: Sequence[str] = ("F32", "F16", "BF16", "F64"),
    override: Union[bool, str] = False,
    aliases: Sequence[str] = (),
    traits: Sequence[str] = (),
    rank: int = 2,
    round_scalars: bool = True,
    kind: Optional[str] = None,
) -> Dict[str, Any]:
    """Automatically convert a plain Python / NumPy function into a KernelSpec JSON op dict.

    Detects:
      - elementwise (ufuncs, np.where, np.clip, Python ternary/and/or/not),
      - scans (`np.cumsum`, `np.cumprod`),
      - reductions (`np.sum`/`np.mean`/`np.prod`/`np.max`/`np.min`),
      - multi-pass normalizations (keepdims=True mean/var/sum + elementwise epilogue),
      - matmul composites (`@` / `np.matmul`),
      - or last-axis gated activations (`kind="last_axis_halves"`).
    """
    op_name = name or fn.__name__

    if kind == "last_axis_halves":
        rewritten = _rewrite_function_ast(fn)
        return last_axis_halves_kernel(op_name, dtypes=dtypes, override=override, reference_fn=fn)(rewritten)

    if kind == "composite" or (kind is None and _uses_matmul(fn)):
        spec = composite_kernel(op_name, rank=rank, dtypes=dtypes, override=override)(fn)
        spec["_py_fn"] = fn
        return spec

    scan_monoid = _detect_scan_monoid(fn)
    if kind == "scan" or (kind is None and scan_monoid is not None):
        return scan_kernel(
            op_name,
            monoid=scan_monoid or "ADD",
            dtypes=dtypes,
            override=override,
            reference_fn=fn,
        )

    rewritten = _rewrite_function_ast(fn)

    if kind == "norm" or (kind is None and _uses_norm_pattern(fn)):
        sig = inspect.signature(fn)
        capture = _NormCapture()
        # First pass: count tensor params and locate epsilon scalar.
        tensor_params: List[str] = []
        scalar_defaults: List[float] = []
        for pname, param in sig.parameters.items():
            if pname in ("axis", "keepdims", "keep_dims"):
                continue
            if param.default is inspect.Parameter.empty:
                tensor_params.append(pname)
            elif isinstance(param.default, (int, float)) and not isinstance(param.default, bool):
                scalar_defaults.append(float(param.default))
        # Placeholder indices for parameters: shifted after passes once passes are known,
        # so give each extra param a distinct high sentinel index first and remap!
        param_sentinel_base = 100
        call_args: List[Any] = []
        t_idx = 0
        s_idx = 0
        for pname, param in sig.parameters.items():
            if pname in ("axis", "keepdims", "keep_dims"):
                call_args.append(-1 if pname == "axis" else True)
            elif param.default is inspect.Parameter.empty:
                if t_idx == 0:
                    call_args.append(capture.make_proxy(0))
                else:
                    call_args.append(capture.make_proxy(param_sentinel_base + (t_idx - 1)))
                t_idx += 1
            elif isinstance(param.default, (int, float)) and not isinstance(param.default, bool):
                call_args.append(_NormProxyExpr(capture, scalar_param(s_idx)))
                s_idx += 1
            else:
                call_args.append(param.default)

        epilogue_raw = _coerce(rewritten(*call_args))
        n_passes = len(capture.passes)
        n_extra_params = max(0, len(tensor_params) - 1)
        # In NormProgram epilogue: input(0)=x, input(1..n_passes)=pass results,
        # input(1+n_passes .. 1+n_passes+n_extra_params-1)=extra params.
        remap = {param_sentinel_base + k: input_var(1 + n_passes + k) for k in range(n_extra_params)}
        epilogue = _remap_inputs(epilogue_raw, remap)
        remapped_passes = [
            NormPass(
                p.monoid,
                map_expr=_remap_inputs(p.map_expr, remap) if p.map_expr is not None else None,
                finalize_expr=p.finalize_expr,
            )
            for p in capture.passes
        ]
        return norm_kernel(
            op_name,
            passes=remapped_passes,
            epilogue=epilogue,
            num_params=n_extra_params,
            axis_iarg=-1,
            reads_epsilon=bool(scalar_defaults),
            epsilon_default=scalar_defaults[0] if scalar_defaults else 1e-6,
            dtypes=dtypes,
            override=override,
            reference_fn=fn,
        )

    if kind == "reduction" or (kind is None and _uses_reduction(fn)):
        sig = inspect.signature(fn)
        capture = _ReductionCapture()
        call_args: List[Any] = []
        scalar_specs: List[ScalarSpec] = []
        n_tensors = 0

        for pname, param in sig.parameters.items():
            if pname in ("axis", "keepdims", "keep_dims"):
                call_args.append(None if pname == "axis" else False)
            elif param.default is inspect.Parameter.empty:
                call_args.append(capture.make_proxy_input(n_tensors))
                n_tensors += 1
            elif isinstance(param.default, (int, float)) and not isinstance(param.default, bool):
                sidx = len(scalar_specs)
                scalar_specs.append(ScalarSpec(name=pname, t_arg_index=sidx, default=float(param.default)))
                sc = scalar_param(sidx)
                call_args.append(storage_round(sc) if round_scalars else sc)
            else:
                call_args.append(param.default)

        if n_tensors != 1:
            raise ValueError(f"from_numpy reduction '{op_name}' expects 1 tensor input, got {n_tensors}")

        finalize_expr = _coerce(rewritten(*call_args))
        if capture.captured is None:
            raise ValueError(f"Function '{op_name}' looked like a reduction but did not invoke a NumPy reduction")
        _, init_e, comb_e, _ = capture.captured

        spec = reduction_kernel(
            op_name,
            init=lambda: init_e,
            combine=lambda acc, x: comb_e,
            finalize=lambda acc, cnt: finalize_expr,
            dtypes=dtypes,
            override=override,
            scalars=scalar_specs,
        )
        spec["_py_fn"] = fn
        return spec

    spec = elementwise_kernel(
        op_name,
        dtypes=dtypes,
        override=override,
        aliases=aliases,
        traits=traits,
        round_scalars=round_scalars,
    )(rewritten)
    # Keep original Python/NumPy callable for live NumPy parity checks!
    spec["_py_fn"] = fn
    return spec
