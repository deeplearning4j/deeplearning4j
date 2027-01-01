# Copyright (c) Eclipse Deeplearning4j
# SPDX-License-Identifier: Apache-2.0
"""High-level decorators, RowGraph tracer, and JSON bundle emitter for KernelSpecSideLoader."""

from __future__ import annotations

import inspect
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .expr import Expr, _coerce, input_var, scalar_param, storage_round


@dataclass
class ScalarSpec:
    name: str
    t_arg_index: int
    default: float = 0.0
    required: bool = False
    exact_compare: bool = False

    def to_json(self) -> Dict[str, Any]:
        obj: Dict[str, Any] = {
            "name": self.name,
            "tArgIndex": self.t_arg_index,
            "default": float(self.default),
            "required": bool(self.required),
        }
        if self.exact_compare:
            obj["exactCompare"] = True
        return obj


@dataclass
class NormPass:
    monoid: str
    map_expr: Optional[Expr] = None
    finalize_expr: Optional[Expr] = None
    start: Optional[float] = None
    map_materialized: bool = False

    def to_json(self) -> Dict[str, Any]:
        obj: Dict[str, Any] = {"monoid": self.monoid}
        if self.start is not None:
            obj["start"] = float(self.start)
        if self.map_expr is not None:
            obj["map"] = self.map_expr.to_json()
        if self.finalize_expr is not None:
            obj["finalize"] = self.finalize_expr.to_json()
        if self.map_materialized:
            obj["mapMaterialized"] = True
        return obj


def _normalize_override(override: Union[bool, str]) -> Any:
    if override is False or override == "none":
        return False
    if override is True or override == "math":
        return "math"
    if override == "replace":
        return "replace"
    raise ValueError(f"override must be False, True, 'math', or 'replace', got {override!r}")


def elementwise_kernel(
    name: str,
    *,
    dtypes: Sequence[str] = ("F32", "F16", "BF16", "F64"),
    category: Optional[str] = None,
    override: Union[bool, str] = False,
    aliases: Sequence[str] = (),
    traits: Sequence[str] = (),
    shape_rule: Optional[str] = None,
    output_dtype: Optional[str] = None,
    round_scalars: bool = True,
) -> Callable[[Callable[..., Expr]], Dict[str, Any]]:
    """Trace a Python/NumPy function into a KernelSpec elementwise op descriptor.

    Positional parameters without defaults become tensor inputs (0..K-1); parameters with numeric
    defaults become ScalarParam entries bound to tArgs (0..S-1).
    """

    def decorator(fn: Callable[..., Expr]) -> Dict[str, Any]:
        sig = inspect.signature(fn)
        tensor_params: List[str] = []
        scalar_specs: List[ScalarSpec] = []
        call_args: List[Expr] = []

        for pname, param in sig.parameters.items():
            if param.default is inspect.Parameter.empty:
                idx = len(tensor_params)
                tensor_params.append(pname)
                call_args.append(input_var(idx))
            else:
                if not isinstance(param.default, (int, float)):
                    raise TypeError(f"Scalar parameter '{pname}' must have a numeric default, got {param.default!r}")
                sidx = len(scalar_specs)
                scalar_specs.append(ScalarSpec(name=pname, t_arg_index=sidx, default=float(param.default)))
                sc = scalar_param(sidx)
                call_args.append(storage_round(sc) if round_scalars else sc)

        num_inputs = len(tensor_params)
        if num_inputs == 0:
            raise ValueError(f"elementwise_kernel '{name}' requires at least 1 tensor input parameter")

        result = fn(*call_args)
        if isinstance(result, (tuple, list)):
            root_expr = _coerce(result[0])
            extra_exprs = [_coerce(r) for r in result[1:]]
        else:
            root_expr = _coerce(result)
            extra_exprs = []

        ov = _normalize_override(override)
        op_obj: Dict[str, Any] = {"name": name}
        if ov is not False:
            op_obj["override"] = ov
        if category is not None:
            op_obj["category"] = category
        elif ov != "math":
            if num_inputs == 1:
                op_obj["category"] = "UNARY_ELEMENTWISE"
            elif num_inputs == 2:
                op_obj["category"] = "BINARY_ELEMENTWISE"
            elif num_inputs == 3:
                op_obj["category"] = "TERNARY_ELEMENTWISE"
            else:
                op_obj["category"] = "SHAPE_MAPPED_ELEMENTWISE"
        if ov != "math":
            op_obj["numInputs"] = num_inputs
            op_obj["dtypes"] = list(dtypes)
        elif dtypes != ("F32", "F16", "BF16", "F64"):
            op_obj["dtypes"] = list(dtypes)
        if aliases:
            op_obj["aliases"] = list(aliases)
        if traits:
            op_obj["traits"] = list(traits)
        if shape_rule is not None:
            op_obj["shapeRule"] = shape_rule
        if output_dtype is not None:
            op_obj["outputDtype"] = output_dtype
        if scalar_specs:
            op_obj["scalars"] = [s.to_json() for s in scalar_specs]
        op_obj["body"] = root_expr.to_json(extra_exprs)
        op_obj["_py_fn"] = fn
        return op_obj

    return decorator


def reduction_kernel(
    name: str,
    *,
    init: Callable[[], Expr],
    combine: Callable[[Expr, Expr], Expr],
    finalize: Optional[Callable[[Expr, Expr], Expr]] = None,
    dtypes: Sequence[str] = ("F32", "F16", "BF16", "F64"),
    axes: str = "INPUT_THEN_IARGS",
    keep_dims: str = "BARG_THEN_TARG",
    empty_axes_is_identity: bool = False,
    override: Union[bool, str] = False,
    scalars: Sequence[ScalarSpec] = (),
    reference_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Build a KernelSpec REDUCTION triple descriptor from Python/NumPy lambdas."""
    init_e = _coerce(init())
    comb_e = _coerce(combine(input_var(0), input_var(1)))
    fin_e = _coerce(finalize(input_var(0), input_var(1))) if finalize is not None else input_var(0)

    ov = _normalize_override(override)
    op_obj: Dict[str, Any] = {
        "name": name,
        "category": "REDUCTION",
        "numInputs": 1,
        "dtypes": list(dtypes),
        "reduceArgs": {
            "axes": axes,
            "keepDims": keep_dims,
            "emptyAxesIsIdentity": bool(empty_axes_is_identity),
        },
        "reduction": {
            "init": init_e.to_json(),
            "combine": comb_e.to_json(),
            "finalize": fin_e.to_json(),
        },
    }
    if ov is not False:
        op_obj["override"] = ov
    if scalars:
        op_obj["scalars"] = [s.to_json() for s in scalars]
    if reference_fn is not None:
        op_obj["_py_fn"] = reference_fn
    return op_obj


def scan_kernel(
    name: str,
    *,
    monoid: str = "ADD",
    data_input: int = 0,
    negate_reverse: bool = False,
    dtypes: Sequence[str] = ("F32", "F64", "I32", "I64"),
    override: Union[bool, str] = False,
    reference_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Build a KernelSpec SCAN descriptor (cumsum / cumprod / affine prefix scan)."""
    ov = _normalize_override(override)
    op_obj: Dict[str, Any] = {
        "name": name,
        "category": "SCAN",
        "numInputs": 1,
        "dtypes": list(dtypes),
        "shapeRule": "SAME_AS_INPUT0",
        "scanArgs": {
            "monoid": monoid.upper(),
            "dataOperandIndex": int(data_input),
            "negateReverse": bool(negate_reverse),
        },
    }
    if ov is not False:
        op_obj["override"] = ov
    if reference_fn is not None:
        op_obj["_py_fn"] = reference_fn
    return op_obj


def last_axis_halves_kernel(
    name: str,
    *,
    dtypes: Sequence[str] = ("F32", "F16", "BF16", "F64"),
    override: Union[bool, str] = False,
    reference_fn: Optional[Callable[..., Any]] = None,
) -> Callable[[Callable[[Expr, Expr], Expr]], Dict[str, Any]]:
    """Build a FUSED_LLM lastAxisHalves descriptor (e.g., SwiGLU / GeGLU / ReGLU).

    Decorated function receives ``(first_half, second_half)`` as symbolic ``Expr``s.
    """

    def decorator(fn: Callable[[Expr, Expr], Expr]) -> Dict[str, Any]:
        expr = _coerce(fn(input_var(0), input_var(1)))
        ov = _normalize_override(override)
        op_obj: Dict[str, Any] = {
            "name": name,
            "category": "FUSED_LLM",
            "numInputs": 1,
            "dtypes": list(dtypes),
            "shapeRule": "LAST_AXIS_HALVES",
            "lastAxisHalves": expr.to_json(),
        }
        if ov is not False:
            op_obj["override"] = ov
        if reference_fn is not None:
            op_obj["_py_fn"] = reference_fn
        else:
            op_obj["_py_halves_fn"] = fn
        return op_obj

    return decorator


def matmul_epilogue_kernel(
    name: str,
    *,
    bias_input: int = -1,
    optional_bias: bool = False,
    dtypes: Sequence[str] = ("F32", "F16", "BF16", "F64"),
    override: Union[bool, str] = False,
    reference_fn: Optional[Callable[..., Any]] = None,
) -> Callable[[Callable[..., Expr]], Dict[str, Any]]:
    """Build a MATMUL descriptor with a fused elementwise epilogue over (contraction, [bias])."""

    def decorator(fn: Callable[..., Expr]) -> Dict[str, Any]:
        sig = inspect.signature(fn)
        n_ep = len(sig.parameters)
        expr = _coerce(fn(*[input_var(i) for i in range(n_ep)]))
        ov = _normalize_override(override)
        num_inputs = 3 if bias_input >= 0 else 2
        op_obj: Dict[str, Any] = {
            "name": name,
            "category": "MATMUL",
            "numInputs": num_inputs,
            "dtypes": list(dtypes),
            "shapeRule": "MATMUL",
            "matmulExpansion": "GEMM",
            "matmulEpilogue": expr.to_json(),
        }
        if bias_input >= 0:
            op_obj["matmulArgs"] = {
                "biasInput": int(bias_input),
                "optionalBias": bool(optional_bias),
            }
        if ov is not False:
            op_obj["override"] = ov
        if reference_fn is not None:
            op_obj["_py_fn"] = reference_fn
        return op_obj

    return decorator


def conv_epilogue_kernel(
    name: str,
    *,
    expansion: str = "CONV2D",
    spatial_rank: int = 0,
    causal: bool = False,
    num_inputs: int = 3,
    dtypes: Sequence[str] = ("F32", "F16", "BF16", "F64"),
    override: Union[bool, str] = False,
) -> Callable[[Callable[[Expr], Expr]], Dict[str, Any]]:
    """Build a CONVOLUTION descriptor with a fused activation epilogue over biased sum INPUT(0)."""

    def decorator(fn: Callable[[Expr], Expr]) -> Dict[str, Any]:
        expr = _coerce(fn(input_var(0)))
        ov = _normalize_override(override)
        op_obj: Dict[str, Any] = {
            "name": name,
            "category": "CONVOLUTION",
            "numInputs": int(num_inputs),
            "dtypes": list(dtypes),
            "convolutionExpansion": expansion.upper(),
            "convolutionSpatialRank": int(spatial_rank),
            "convolutionCausal": bool(causal),
            "convolutionEpilogue": expr.to_json(),
        }
        if ov is not False:
            op_obj["override"] = ov
        return op_obj

    return decorator


def rotation_kernel(
    name: str,
    *,
    element_fn: Callable[..., Expr],
    angle_fn: Callable[..., Expr],
    data_input: int = 0,
    position_input: int = 1,
    num_inputs: int = 2,
    dtypes: Sequence[str] = ("F32", "F16", "BF16", "F64"),
    override: Union[bool, str] = False,
    reference_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Build a ROPE descriptor with custom element rotation and angle expressions."""
    el_n = len(inspect.signature(element_fn).parameters)
    an_n = len(inspect.signature(angle_fn).parameters)
    ov = _normalize_override(override)
    op_obj: Dict[str, Any] = {
        "name": name,
        "category": "ROPE",
        "numInputs": int(num_inputs),
        "dtypes": list(dtypes),
        "shapeRule": "SAME_AS_INPUT0",
        "rotaryArgs": {
            "dataInput": int(data_input),
            "positionInput": int(position_input),
        },
        "rotationPrograms": {
            "element": _coerce(element_fn(*[input_var(i) for i in range(el_n)])).to_json(),
            "angle": _coerce(angle_fn(*[input_var(i) for i in range(an_n)])).to_json(),
        },
    }
    if ov is not False:
        op_obj["override"] = ov
    if reference_fn is not None:
        op_obj["_py_fn"] = reference_fn
    return op_obj


def position_bias_kernel(
    name: str,
    *,
    dtypes: Sequence[str] = ("F32", "F16", "BF16", "F64"),
    override: Union[bool, str] = False,
    reference_fn: Optional[Callable[..., Any]] = None,
) -> Callable[[Callable[[Expr, Expr, Expr, Expr], Expr]], Dict[str, Any]]:
    """Build a FUSED_ATTENTION positionBias descriptor (e.g. ALiBi): fn(score, head, distance, heads)."""

    def decorator(fn: Callable[[Expr, Expr, Expr, Expr], Expr]) -> Dict[str, Any]:
        expr = _coerce(fn(input_var(0), input_var(1), input_var(2), scalar_param(0)))
        ov = _normalize_override(override)
        op_obj: Dict[str, Any] = {
            "name": name,
            "category": "FUSED_ATTENTION",
            "numInputs": 1,
            "dtypes": list(dtypes),
            "shapeRule": "SAME_AS_INPUT0",
            "positionBias": expr.to_json(),
        }
        if ov is not False:
            op_obj["override"] = ov
        if reference_fn is not None:
            op_obj["_py_fn"] = reference_fn
        return op_obj

    return decorator


def shape_mapped_kernel(
    name: str,
    *,
    num_inputs: int = 1,
    last_axis_scale_num: int = 1,
    last_axis_scale_den: int = 1,
    last_axis_offset: int = 0,
    dtypes: Sequence[str] = ("F32", "F16", "BF16", "F64"),
    override: Union[bool, str] = False,
    reference_fn: Optional[Callable[..., Any]] = None,
) -> Callable[[Callable[[], Expr]], Dict[str, Any]]:
    """Build a SHAPE_MAPPED_ELEMENTWISE descriptor using output_coord / input_last_axis_at / input_gather."""

    def decorator(fn: Callable[[], Expr]) -> Dict[str, Any]:
        expr = _coerce(fn())
        ov = _normalize_override(override)
        op_obj: Dict[str, Any] = {
            "name": name,
            "category": "SHAPE_MAPPED_ELEMENTWISE",
            "numInputs": int(num_inputs),
            "dtypes": list(dtypes),
            "shapeRule": "LAST_AXIS_SCALE",
            "lastAxisScaleNum": int(last_axis_scale_num),
            "lastAxisScaleDen": int(last_axis_scale_den),
            "lastAxisOffset": int(last_axis_offset),
            "alignments": ["GATHERED"] * int(num_inputs),
            "body": expr.to_json(),
        }
        if ov is not False:
            op_obj["override"] = ov
        if reference_fn is not None:
            op_obj["_py_fn"] = reference_fn
        return op_obj

    return decorator


def norm_kernel(
    name: str,
    *,
    passes: Sequence[NormPass],
    epilogue: Expr,
    prologue: Optional[Expr] = None,
    data_input: int = 0,
    num_params: int = 0,
    axis_iarg: int = -1,
    reads_epsilon: bool = True,
    epsilon_default: float = 1e-6,
    streams: int = 1,
    dtypes: Sequence[str] = ("F32", "F16", "BF16", "F64"),
    override: Union[bool, str] = False,
    reference_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Build a KernelSpec normAuthored descriptor."""
    prog: Dict[str, Any] = {
        "streams": int(streams),
        "passes": [p.to_json() for p in passes],
        "epilogue": epilogue.to_json(),
    }
    if prologue is not None:
        prog["prologue"] = prologue.to_json()

    ov = _normalize_override(override)
    op_obj: Dict[str, Any] = {
        "name": name,
        "category": "NORMALIZATION",
        "numInputs": 1 + int(num_params),
        "dtypes": list(dtypes),
        "shapeRule": "SAME_AS_INPUT0",
        "normAuthored": {
            "dataInput": int(data_input),
            "numParams": int(num_params),
            "axisIArg": int(axis_iarg),
            "readsEpsilon": bool(reads_epsilon),
            "epsilonDefault": float(epsilon_default),
            "program": prog,
        },
    }
    if ov is not False:
        op_obj["override"] = ov
    if reference_fn is not None:
        op_obj["_py_fn"] = reference_fn
    return op_obj


def loss_kernel(
    name: str,
    *,
    element: Callable[[Expr, Expr], Expr],
    d_pred: Optional[Callable[[Expr, Expr], Expr]] = None,
    d_labels: Optional[Callable[[Expr, Expr], Expr]] = None,
    output_count: int = 1,
    dtypes: Sequence[str] = ("F32", "F64"),
    override: Union[bool, str] = False,
    reference_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Build a KernelSpec lossReductionAuthored descriptor."""
    lra: Dict[str, Any] = {
        "outputCount": int(output_count),
        "element": _coerce(element(input_var(0), input_var(1))).to_json(),
    }
    if d_pred is not None:
        lra["dElementDPred"] = _coerce(d_pred(input_var(0), input_var(1))).to_json()
    if d_labels is not None:
        lra["dElementDLabels"] = _coerce(d_labels(input_var(0), input_var(1))).to_json()

    ov = _normalize_override(override)
    op_obj: Dict[str, Any] = {
        "name": name,
        "category": "REDUCTION",
        "numInputs": 3,
        "dtypes": list(dtypes),
        "shapeRule": "LOSS_REDUCTION",
        "lossReductionAuthored": lra,
    }
    if ov is not False:
        op_obj["override"] = ov
    if reference_fn is not None:
        op_obj["_py_fn"] = reference_fn
    return op_obj


# --- RowGraph symbolic tensor tracer (supports @, +, -, *, / and arbitrary row calls) ---

class _RowTensor:
    def __init__(self, builder: "RowGraphBuilder", ref: Dict[str, Any]) -> None:
        self._b = builder
        self._ref = ref

    def __matmul__(self, other: "_RowTensor") -> "_RowTensor":
        return self._b.call("matmul", [self, other], i_args=[0, 0])

    def __add__(self, other: Union["_RowTensor", float, int, "_RowTArg"]) -> "_RowTensor":
        if isinstance(other, _RowTensor):
            return self._b.call("add", [self, other])
        return self._b.call("add_scalar", [self], t_args=[other])

    def __sub__(self, other: Union["_RowTensor", float, int, "_RowTArg"]) -> "_RowTensor":
        if isinstance(other, _RowTensor):
            return self._b.call("subtract", [self, other])
        return self._b.call("sub_scalar", [self], t_args=[other])

    def __mul__(self, other: Union["_RowTensor", float, int, "_RowTArg"]) -> "_RowTensor":
        if isinstance(other, _RowTensor):
            return self._b.call("multiply", [self, other])
        return self._b.call("mul_scalar", [self], t_args=[other])

    def __rmul__(self, other: Union[float, int, "_RowTArg"]) -> "_RowTensor":
        return self.__mul__(other)

    def __truediv__(self, other: Union["_RowTensor", float, int, "_RowTArg"]) -> "_RowTensor":
        if isinstance(other, _RowTensor):
            return self._b.call("divide", [self, other])
        return self._b.call("div_scalar", [self], t_args=[other])

    def __neg__(self) -> "_RowTensor":
        return self._b.call("neg", [self])

    def matmul(self, other: "_RowTensor", *, trans_a: bool = False, trans_b: bool = False) -> "_RowTensor":
        return self._b.call("matmul", [self, other], i_args=[1 if trans_a else 0, 1 if trans_b else 0])

    def transpose(self, perm: Optional[Sequence[int]] = None) -> "_RowTensor":
        return self._b.call("transpose", [self], i_args=list(perm) if perm is not None else [])

    def reshape(self, shape: Sequence[int]) -> "_RowTensor":
        return self._b.call("reshape", [self], i_args=[int(d) for d in shape])

    def sum(self, axis: Optional[Union[int, Sequence[int]]] = None, keepdims: bool = False) -> "_RowTensor":
        ax = [] if axis is None else ([int(axis)] if isinstance(axis, int) else [int(a) for a in axis])
        return self._b.call("reduce_sum", [self], i_args=ax, b_args=[bool(keepdims)])

    def mean(self, axis: Optional[Union[int, Sequence[int]]] = None, keepdims: bool = False) -> "_RowTensor":
        ax = [] if axis is None else ([int(axis)] if isinstance(axis, int) else [int(a) for a in axis])
        return self._b.call("reduce_mean", [self], i_args=ax, b_args=[bool(keepdims)])

    def relu(self) -> "_RowTensor":
        return self._b.call("relu", [self], t_args=[0.0])

    def silu(self) -> "_RowTensor":
        return self._b.call("silu", [self])

    def gelu(self) -> "_RowTensor":
        return self._b.call("gelu", [self])

    def sigmoid(self) -> "_RowTensor":
        return self._b.call("sigmoid", [self])

    def tanh(self) -> "_RowTensor":
        return self._b.call("tanh", [self])

    def softmax(self, axis: int = -1) -> "_RowTensor":
        return self._b.call("softmax", [self], i_args=[int(axis)])

    def rms_norm(self, gain: "_RowTensor", eps: Union[float, "_RowTArg"] = 1e-6) -> "_RowTensor":
        return self._b.call("rms_norm", [self, gain], t_args=[eps])

    def layer_norm(self, gain: "_RowTensor", bias: Optional["_RowTensor"] = None,
                   eps: Union[float, "_RowTArg"] = 1e-5) -> "_RowTensor":
        ops = [self, gain] if bias is None else [self, gain, bias]
        return self._b.call("layer_norm", ops, t_args=[eps])

    def call_row(self, row: str, *others: "_RowTensor", i_args: Sequence[Any] = (),
                 t_args: Sequence[Any] = (), b_args: Sequence[Any] = ()) -> "_RowTensor":
        return self._b.call(row, [self, *others], i_args=i_args, t_args=t_args, b_args=b_args)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        if method != "__call__":
            return NotImplemented
        name = ufunc.__name__
        unary_map = {
            "negative": "neg",
            "absolute": "abs",
            "exp": "exp",
            "log": "log",
            "sqrt": "sqrt",
            "tanh": "tanh",
            "sin": "sin",
            "cos": "cos",
            "floor": "floor",
            "ceil": "ceil",
        }
        if name in unary_map and len(inputs) == 1:
            return self._b.call(unary_map[name], [inputs[0]])
        if name == "matmul" and len(inputs) == 2:
            return self._b.call("matmul", [inputs[0], inputs[1]], i_args=[0, 0])
        if name == "add" and len(inputs) == 2:
            return inputs[0] + inputs[1]
        if name == "subtract" and len(inputs) == 2:
            return inputs[0] - inputs[1]
        if name == "multiply" and len(inputs) == 2:
            return inputs[0] * inputs[1]
        if name in ("true_divide", "divide") and len(inputs) == 2:
            return inputs[0] / inputs[1]
        return NotImplemented

    def __array_function__(self, func: Any, types: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        fname = func.__name__
        if fname == "matmul" and len(args) >= 2:
            return self._b.call("matmul", [args[0], args[1]], i_args=[0, 0])
        if fname == "transpose":
            return args[0].transpose(kwargs.get("axes", args[1] if len(args) > 1 else None))
        if fname == "sum":
            return args[0].sum(axis=kwargs.get("axis", args[1] if len(args) > 1 else None),
                               keepdims=kwargs.get("keepdims", False))
        if fname == "mean":
            return args[0].mean(axis=kwargs.get("axis", args[1] if len(args) > 1 else None),
                                keepdims=kwargs.get("keepdims", False))
        return NotImplemented


@dataclass
class _RowTArg:
    parent_index: int
    default: float = 1.0

    def to_json(self) -> Dict[str, Any]:
        return {"parentTArg": self.parent_index, "default": float(self.default)}


class RowGraphBuilder:
    """Declarative RowGraph builder with NumPy-style @ / + / - / * / / operator overloading."""

    def __init__(self, rank: int = 2) -> None:
        self.rank = rank
        self.nodes: List[Dict[str, Any]] = []

    def input(self, idx: int) -> _RowTensor:
        return _RowTensor(self, {"input": int(idx)})

    def call(
        self,
        row: str,
        operands: Sequence[_RowTensor],
        *,
        i_args: Sequence[Any] = (),
        t_args: Sequence[Any] = (),
        b_args: Sequence[Any] = (),
    ) -> _RowTensor:
        idx = len(self.nodes)
        node: Dict[str, Any] = {
            "row": row,
            "operands": [op._ref for op in operands],
            "result": {"node": idx},
        }
        if i_args:
            node["iArgs"] = list(i_args)
        if t_args:
            node["tArgs"] = [a.to_json() if isinstance(a, _RowTArg) else a for a in t_args]
        if b_args:
            node["bArgs"] = list(b_args)
        self.nodes.append(node)
        return _RowTensor(self, {"node": idx})

    def finish(self, outputs: Sequence[_RowTensor], real_inputs: int) -> Dict[str, Any]:
        if not self.nodes:
            raise ValueError("RowGraph has no nodes")
        for out_idx, out_tensor in enumerate(outputs):
            if "node" not in out_tensor._ref:
                raise ValueError("RowGraph outputs must be produced by a node call")
            self.nodes[out_tensor._ref["node"]]["result"] = {"output": out_idx}
        return {
            "rank": self.rank,
            "realInputs": real_inputs,
            "realOutputs": len(outputs),
            "nodes": self.nodes,
        }


def composite_kernel(
    name: str,
    *,
    rank: int = 2,
    category: str = "MATMUL",
    dtypes: Sequence[str] = ("F32", "F16", "BF16"),
    override: Union[bool, str] = False,
) -> Callable[[Callable[..., Any]], Dict[str, Any]]:
    """Trace a Python function using @ / + / - / * / / (and optional RowGraphBuilder) into a RowGraph."""

    def decorator(fn: Callable[..., Any]) -> Dict[str, Any]:
        sig = inspect.signature(fn)
        builder = RowGraphBuilder(rank=rank)
        call_args: List[Any] = []
        n_inputs = 0
        n_targs = 0

        for _, param in sig.parameters.items():
            if param.default is inspect.Parameter.empty:
                call_args.append(builder.input(n_inputs))
                n_inputs += 1
            else:
                call_args.append(_RowTArg(parent_index=n_targs, default=float(param.default)))
                n_targs += 1

        out = fn(*call_args)
        outs = list(out) if isinstance(out, (tuple, list)) else [out]
        comp = builder.finish(outs, real_inputs=n_inputs)

        ov = _normalize_override(override)
        op_obj: Dict[str, Any] = {
            "name": name,
            "category": category,
            "numInputs": n_inputs,
            "dtypes": list(dtypes),
            "shapeRule": "ROW_GRAPH_PROPAGATE",
            "composite": comp,
        }
        if ov is not False:
            op_obj["override"] = ov
        op_obj["_py_fn"] = fn
        return op_obj

    return decorator


# --- Pure-Python ExprGraph evaluator for pre-flight NumPy parity verification ---

def _eval_expr_json(graph: Dict[str, Any], inputs: Sequence[float], scalars: Sequence[float]) -> float:
    lets = graph.get("let", {}) if isinstance(graph, dict) and ("root" in graph or "let" in graph) else {}
    root = graph["root"] if isinstance(graph, dict) and "root" in graph else graph
    memo: Dict[str, float] = {}

    def ev(node: Any) -> float:
        if isinstance(node, (int, float)):
            return float(node)
        if "ref" in node:
            k = node["ref"]
            if k not in memo:
                memo[k] = ev(lets[k])
            return memo[k]
        if "input" in node:
            return float(inputs[node["input"]])
        if "scalar" in node:
            return float(scalars[node["scalar"]])
        if "const" in node:
            return float(node["const"])
        op = node["op"].upper()
        a = [ev(arg) for arg in node.get("args", ())]
        if op == "STORAGE_ROUND": return a[0]
        if op == "NEG": return -a[0]
        if op == "ABS": return abs(a[0])
        if op == "EXP": return math.exp(a[0])
        if op == "EXPM1": return math.expm1(a[0])
        if op == "LOG": return math.log(a[0])
        if op == "LOG1P": return math.log1p(a[0])
        if op == "LOG2": return math.log2(a[0])
        if op == "LOG10": return math.log10(a[0])
        if op == "SQRT": return math.sqrt(a[0])
        if op == "TANH": return math.tanh(a[0])
        if op == "SIN": return math.sin(a[0])
        if op == "COS": return math.cos(a[0])
        if op == "TAN": return math.tan(a[0])
        if op == "SINH": return math.sinh(a[0])
        if op == "COSH": return math.cosh(a[0])
        if op == "ASIN": return math.asin(a[0])
        if op == "ACOS": return math.acos(a[0])
        if op == "ATAN": return math.atan(a[0])
        if op == "ASINH": return math.asinh(a[0])
        if op == "ACOSH": return math.acosh(a[0])
        if op == "ATANH": return math.atanh(a[0])
        if op == "ERF": return math.erf(a[0])
        if op == "ERFC": return math.erfc(a[0])
        if op == "FLOOR": return float(math.floor(a[0]))
        if op == "CEIL": return float(math.ceil(a[0]))
        if op == "ROUND": return float(math.copysign(math.floor(abs(a[0]) + 0.5), a[0]))
        if op == "RINT": return float(round(a[0]))
        if op == "TRUNC": return float(math.trunc(a[0]))
        if op == "LGAMMA": return math.lgamma(a[0])
        if op == "TRUTH": return 1.0 if a[0] != 0.0 else 0.0
        if op == "CONVERT": return a[0]
        if op in ("FAST_EXP", "FAST_EXP_APPROX"): return math.exp(a[0])
        if op == "EXP_SCALED": return math.exp(a[0] * a[1])
        if op == "SQRT_SEED": return math.sqrt(a[0])
        if op == "NOT": return 0.0 if a[0] != 0.0 else 1.0
        if op == "BIT_AND": return float(int(a[0]) & int(a[1]))
        if op == "BIT_OR": return float(int(a[0]) | int(a[1]))
        if op == "BIT_XOR": return float(int(a[0]) ^ int(a[1]))
        if op == "BIT_NOT": return float(~int(a[0]))
        if op == "SHL": return float(int(a[0]) << int(a[1]))
        if op == "SHR": return float(int(a[0]) >> int(a[1]))
        if op == "ADD": return a[0] + a[1]
        if op == "SUB": return a[0] - a[1]
        if op == "MUL": return a[0] * a[1]
        if op == "DIV": return a[0] / a[1]
        if op == "POW": return math.pow(a[0], a[1])
        if op == "MIN": return min(a[0], a[1])
        if op == "MAX": return max(a[0], a[1])
        if op == "ATAN2": return math.atan2(a[0], a[1])
        if op == "FMOD": return math.fmod(a[0], a[1])
        if op == "REMAINDER": return math.remainder(a[0], a[1])
        if op in ("CMP_LT", "LT"): return 1.0 if a[0] < a[1] else 0.0
        if op in ("CMP_LE", "LE"): return 1.0 if a[0] <= a[1] else 0.0
        if op in ("CMP_GT", "GT"): return 1.0 if a[0] > a[1] else 0.0
        if op in ("CMP_GE", "GE"): return 1.0 if a[0] >= a[1] else 0.0
        if op in ("CMP_EQ", "EQ"): return 1.0 if a[0] == a[1] else 0.0
        if op in ("CMP_NE", "NE"): return 1.0 if a[0] != a[1] else 0.0
        if op == "AND": return 1.0 if (a[0] != 0.0 and a[1] != 0.0) else 0.0
        if op == "OR": return 1.0 if (a[0] != 0.0 or a[1] != 0.0) else 0.0
        if op == "SELECT": return a[1] if a[0] != 0.0 else a[2]
        if op == "FMA": return a[0] * a[1] + a[2]
        raise NotImplementedError(f"Evaluator does not support op {op}")

    return ev(root)


def tuning_rule(
    rule_id: str,
    *,
    match: Optional[Dict[str, Any]] = None,
    priority: int = 0,
    lane: Optional[str] = None,
    lanes: Optional[Sequence[str]] = None,
    schedule: Optional[Dict[str, Any]] = None,
    cuda: Optional[Dict[str, Any]] = None,
    triton: Optional[Dict[str, Any]] = None,
    vulkan: Optional[Dict[str, Any]] = None,
    cpu: Optional[Dict[str, Any]] = None,
    device_profile_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a per-backend KernelSpec v2 tuning rule (lane, workgroup/block, tiles, warps/stages, fusion caps)."""
    if not rule_id or not rule_id.strip():
        raise ValueError("tuning_rule requires a non-empty rule_id")
    obj: Dict[str, Any] = {"id": rule_id}
    if priority != 0:
        obj["priority"] = int(priority)
    if match:
        obj["match"] = dict(match)
    if lane:
        obj["lane"] = lane
    if lanes:
        obj["lanes"] = list(lanes)
    if schedule:
        obj["schedule"] = dict(schedule)
    if cuda:
        obj["cuda"] = dict(cuda)
    if triton:
        obj["triton"] = dict(triton)
    if vulkan:
        obj["vulkan"] = dict(vulkan)
    if cpu:
        obj["cpu"] = dict(cpu)
    if device_profile_override:
        obj["deviceProfileOverride"] = device_profile_override
    return obj


def policy_rule(
    rule_id: str,
    *,
    match: Optional[Dict[str, Any]] = None,
    priority: int = 0,
    allow_graph_capture: Optional[bool] = None,
    force_compute_precision: Optional[str] = None,
    workspace_budget_mb: Optional[int] = None,
    workspace_budget_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    """Build a JSON v2 runtime policy rule (capture deny-list, compute precision floor, memory budget)."""
    if not rule_id or not rule_id.strip():
        raise ValueError("policy_rule requires a non-empty rule_id")
    obj: Dict[str, Any] = {"id": rule_id}
    if priority != 0:
        obj["priority"] = int(priority)
    if match:
        obj["match"] = dict(match)
    pol: Dict[str, Any] = {}
    if allow_graph_capture is not None:
        pol["allowGraphCapture"] = bool(allow_graph_capture)
    if force_compute_precision is not None:
        pol["forceComputePrecision"] = str(force_compute_precision)
    if workspace_budget_mb is not None:
        pol["workspaceBudgetMB"] = int(workspace_budget_mb)
    if workspace_budget_bytes is not None:
        pol["workspaceBudgetBytes"] = int(workspace_budget_bytes)
    if pol:
        obj["policy"] = pol
    return obj


def rewrite_rule(
    rule_id: str,
    *,
    nodes: Sequence[Dict[str, Any]],
    root: str,
    replace_op: str,
    replace_inputs: Sequence[str],
    priority: int = 0,
    backend: str = "*",
    dtypes: Optional[Sequence[str]] = None,
    t_args: Optional[Sequence[Any]] = None,
    i_args: Optional[Sequence[Any]] = None,
    b_args: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Build a JSON v2 SameDiff subgraph rewrite/fusion rule."""
    if not rule_id or not rule_id.strip():
        raise ValueError("rewrite_rule requires a non-empty rule_id")
    match_obj: Dict[str, Any] = {"backend": backend, "nodes": [dict(n) for n in nodes], "root": root}
    if dtypes:
        match_obj["dtypes"] = list(dtypes)
    rep_obj: Dict[str, Any] = {"op": replace_op, "inputs": list(replace_inputs)}
    if t_args:
        rep_obj["tArgs"] = list(t_args)
    if i_args:
        rep_obj["iArgs"] = list(i_args)
    if b_args:
        rep_obj["bArgs"] = list(b_args)
    obj: Dict[str, Any] = {"id": rule_id, "match": match_obj, "replace": rep_obj}
    if priority != 0:
        obj["priority"] = int(priority)
    return obj


@dataclass
class Bundle:
    bundle_id: str
    ops: List[Dict[str, Any]] = field(default_factory=list)
    schema_version: int = 1
    tests: List[Dict[str, Any]] = field(default_factory=list)
    tunings: List[Dict[str, Any]] = field(default_factory=list)
    policies: List[Dict[str, Any]] = field(default_factory=list)
    rewrites: List[Dict[str, Any]] = field(default_factory=list)
    compatibility: Optional[Dict[str, Any]] = None

    def add(self, op_spec: Dict[str, Any]) -> "Bundle":
        self.ops.append(op_spec)
        return self

    def add_tuning(self, rule: Dict[str, Any]) -> "Bundle":
        self.tunings.append(dict(rule))
        return self

    def add_policy(self, rule: Dict[str, Any]) -> "Bundle":
        self.policies.append(dict(rule))
        return self

    def add_rewrite(self, rule: Dict[str, Any]) -> "Bundle":
        self.rewrites.append(dict(rule))
        return self

    def set_compatibility(
        self,
        *,
        backends: Optional[Sequence[str]] = None,
        min_dl4j_version: Optional[str] = None,
        max_dl4j_version: Optional[str] = None,
    ) -> "Bundle":
        compat: Dict[str, Any] = {}
        if backends:
            compat["backends"] = list(backends)
        if min_dl4j_version:
            compat["minDl4jVersion"] = min_dl4j_version
        if max_dl4j_version:
            compat["maxDl4jVersion"] = max_dl4j_version
        self.compatibility = compat if compat else None
        return self

    def to_dict(self) -> Dict[str, Any]:
        cleaned_ops = [{k: v for k, v in op.items() if not k.startswith("_")} for op in self.ops]
        needs_v2 = bool(self.tunings or self.policies or self.rewrites or self.compatibility)
        out: Dict[str, Any] = {
            "schemaVersion": max(2, self.schema_version) if needs_v2 else self.schema_version,
            "bundleId": self.bundle_id,
        }
        if self.compatibility:
            out["compatibility"] = dict(self.compatibility)
        if cleaned_ops:
            out["ops"] = cleaned_ops
        if self.tunings:
            out["tunings"] = list(self.tunings)
        if self.policies:
            out["policies"] = list(self.policies)
        if self.rewrites:
            out["rewrites"] = list(self.rewrites)
        if self.tests:
            out["tests"] = list(self.tests)
        return out

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json() + "\n", encoding="utf-8")
        return p

    def verify_elementwise(
        self,
        op_name: str,
        sample_inputs: Sequence[Sequence[float]],
        scalars: Sequence[float] = (),
        *,
        atol: float = 1e-6,
    ) -> None:
        """Cross-check emitted JSON ExprGraph against the original Python/NumPy function."""
        spec = next((o for o in self.ops if o["name"] == op_name), None)
        if spec is None:
            raise KeyError(f"Op '{op_name}' not found in bundle '{self.bundle_id}'")
        py_fn = spec.get("_py_fn")
        if py_fn is None:
            raise ValueError(f"Op '{op_name}' was not created via @elementwise_kernel")
        body = spec["body"]
        resolved_scalars = list(scalars)
        for s in spec.get("scalars", ()):
            if len(resolved_scalars) <= s["tArgIndex"]:
                resolved_scalars.append(float(s["default"]))

        n = len(sample_inputs[0])
        for i in range(n):
            pt = [float(col[i]) for col in sample_inputs]
            expected = float(py_fn(*pt, *resolved_scalars))
            actual = _eval_expr_json(body, pt, resolved_scalars)
            if abs(expected - actual) > atol:
                raise AssertionError(
                    f"Parity mismatch for '{op_name}' at sample {i} ({pt}): "
                    f"python={expected} vs emitted_ir={actual} (atol={atol})"
                )
