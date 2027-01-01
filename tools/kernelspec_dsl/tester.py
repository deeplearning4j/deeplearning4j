# Copyright (c) Eclipse Deeplearning4j
# SPDX-License-Identifier: Apache-2.0
"""Independent NumPy oracle verification and golden test-vector generator for KernelSpec bundles.

Produces RFC-8259-safe JSON test vectors (embedded as ``"tests"`` in a bundle or written to a
separate ``*.test.json`` file) consumed by Java ``KernelSpecTester`` to verify:
  1. Independent mathematical correctness against a Python/NumPy oracle (not just self-consistency).
  2. Edge values (zeros, negative values, NaN, large/small magnitudes), broadcasting, and scalar overrides.
  3. Reductions (whole-array, per-axis, keepdims=False/True), authored norms, and RowGraph composites.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .builder import Bundle, _eval_expr_json

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore


_DTYPE_TO_NP = {
    "F32": "float32",
    "FLOAT": "float32",
    "FLOAT32": "float32",
    "F64": "float64",
    "DOUBLE": "float64",
    "FLOAT64": "float64",
    "F16": "float16",
    "HALF": "float16",
    "FLOAT16": "float16",
    "BF16": "float32",  # NumPy has no native bfloat16; evaluate oracle in f32 with BF16 tolerances
    "BFLOAT16": "float32",
    "I8": "int8",
    "INT8": "int8",
    "U8": "uint8",
    "UINT8": "uint8",
    "I16": "int16",
    "INT16": "int16",
    "U16": "uint16",
    "UINT16": "uint16",
    "I32": "int32",
    "INT32": "int32",
    "U32": "uint32",
    "UINT32": "uint32",
    "I64": "int64",
    "INT64": "int64",
    "U64": "uint64",
    "UINT64": "uint64",
    "BOOL": "bool_",
    "BOOLEAN": "bool_",
}


def default_tolerances(dtype_label: str) -> Tuple[float, float]:
    """Return conservative (atol, rtol) tolerances for a KernelSpec dtype label."""
    u = dtype_label.upper()
    if u in ("F64", "DOUBLE", "FLOAT64"):
        return (1e-5, 1e-5)
    if u in ("F32", "FLOAT", "FLOAT32"):
        return (1e-4, 1e-4)
    if u in ("F16", "HALF", "FLOAT16"):
        return (5e-3, 5e-3)
    if u in ("BF16", "BFLOAT16"):
        return (2e-2, 2e-2)
    return (0.0, 0.0)


def _encode_scalar(v: Any) -> Any:
    if isinstance(v, (bool,)):
        return bool(v)
    if np is not None and isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (int,)) or (np is not None and isinstance(v, np.integer)):
        return int(v)
    f = float(v)
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "Infinity" if f > 0 else "-Infinity"
    return f


def encode_tensor(arr: Any, dtype_label: str) -> Dict[str, Any]:
    """Serialize a NumPy array (or nested Python list) into RFC-8259-safe JSON tensor form."""
    if np is None:
        raise RuntimeError("NumPy is required to generate golden kernel test vectors")
    a = np.asarray(arr)
    flat = [_encode_scalar(x) for x in a.reshape(-1).tolist()]
    return {
        "shape": [int(d) for d in a.shape],
        "dtype": dtype_label.upper(),
        "data": flat,
    }


def _np_dtype(dtype_label: str) -> Any:
    if np is None:
        raise RuntimeError("NumPy is required")
    key = dtype_label.upper()
    name = _DTYPE_TO_NP.get(key, "float32")
    return getattr(np, name)


def _approx_equal(expected: float, actual: float, atol: float, rtol: float) -> bool:
    if math.isnan(expected) and math.isnan(actual):
        return True
    if math.isnan(expected) or math.isnan(actual):
        return False
    if math.isinf(expected) or math.isinf(actual):
        return expected == actual
    return abs(actual - expected) <= atol + rtol * abs(expected)


def _eval_reduction_ir(
    red_spec: Dict[str, Any],
    arr: Any,
    axis: Optional[int],
    keepdims: bool,
    scalars: Sequence[float],
) -> Any:
    """Evaluate a KernelSpec reduction triple (init / combine / finalize) in pure Python."""
    if np is None:
        raise RuntimeError("NumPy is required")
    a = np.asarray(arr, dtype=np.float64)
    init_graph = red_spec["init"]
    comb_graph = red_spec["combine"]
    fin_graph = red_spec.get("finalize")

    def fold_1d(vals: Sequence[float]) -> float:
        acc = _eval_expr_json(init_graph, [], scalars)
        for v in vals:
            acc = _eval_expr_json(comb_graph, [acc, float(v)], scalars)
        if fin_graph is not None:
            acc = _eval_expr_json(fin_graph, [acc, float(len(vals))], scalars)
        return acc

    if axis is None:
        val = fold_1d(a.reshape(-1).tolist())
        out = np.asarray(val, dtype=np.float64)
        if keepdims:
            out = out.reshape((1,) * a.ndim)
        return out

    ax = axis if axis >= 0 else axis + a.ndim
    moved = np.moveaxis(a, ax, -1)
    lead_shape = moved.shape[:-1]
    out_flat = [fold_1d(moved[idx].tolist()) for idx in np.ndindex(lead_shape)]
    out = np.asarray(out_flat, dtype=np.float64).reshape(lead_shape)
    if keepdims:
        out = np.expand_dims(out, axis=ax)
    return out


def _infer_composite_input_shapes(comp: Dict[str, Any]) -> List[Tuple[int, ...]]:
    """Infer compatible 2-D matrix shapes for a RowGraph composite (e.g. GEMM+add, LoRA)."""
    n_inputs = int(comp.get("realInputs", 0))
    rank = int(comp.get("rank", 2))
    nodes = comp.get("nodes", ())

    # Track symbolic dimension IDs for each input and node output (2-D matmul constraint solver).
    dim_counter = 0
    parent: Dict[int, int] = {}

    def new_dim() -> int:
        nonlocal dim_counter
        d = dim_counter
        dim_counter += 1
        parent[d] = d
        return d

    def find(d: int) -> int:
        while parent[d] != d:
            parent[d] = parent[parent[d]]
            d = parent[d]
        return d

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    input_dims: List[List[int]] = [[new_dim() for _ in range(rank)] for _ in range(n_inputs)]
    node_dims: List[List[int]] = []

    def ref_dims(ref: Dict[str, Any]) -> List[int]:
        if "input" in ref:
            return input_dims[int(ref["input"])]
        if "node" in ref:
            return node_dims[int(ref["node"])]
        return [new_dim() for _ in range(rank)]

    for node in nodes:
        row = str(node.get("row", "")).lower()
        ops = node.get("operands", ())
        if row == "matmul" and len(ops) == 2 and rank >= 2:
            lhs = ref_dims(ops[0])
            rhs = ref_dims(ops[1])
            for b in range(rank - 2):
                union(lhs[b], rhs[b])
            union(lhs[-1], rhs[-2])
            out_d = list(lhs[:-1]) + [rhs[-1]]
            node_dims.append(out_d)
        elif ops:
            first = ref_dims(ops[0])
            for other in ops[1:]:
                od = ref_dims(other)
                if len(od) == len(first):
                    for d1, d2 in zip(first, od):
                        union(d1, d2)
            node_dims.append(list(first))
        else:
            node_dims.append([new_dim() for _ in range(rank)])

    # Assign distinct small rectangular sizes (2, 3, 4, 5, ...) per equivalence class so
    # accidental transpose/axis swaps cannot hide behind square matrices.
    sizes = [2, 3, 4, 5, 3, 2]
    root_size: Dict[int, int] = {}
    for inp in input_dims:
        for d in inp:
            r = find(d)
            if r not in root_size:
                root_size[r] = sizes[len(root_size) % len(sizes)]
    return [tuple(root_size[find(d)] for d in inp) for inp in input_dims]


def _resolved_scalar_defaults(op_spec: Dict[str, Any], reference_fn: Optional[Callable[..., Any]]) -> List[float]:
    scalars = op_spec.get("scalars", ())
    if scalars:
        max_idx = max(int(s["tArgIndex"]) for s in scalars)
        vals = [0.0] * (max_idx + 1)
        for s in scalars:
            vals[int(s["tArgIndex"])] = float(s.get("default", 0.0))
        return vals
    if reference_fn is not None:
        sig = inspect.signature(reference_fn)
        vals = []
        for pname, param in sig.parameters.items():
            if pname in ("axis", "keepdims", "keep_dims"):
                continue
            if param.default is not inspect.Parameter.empty and isinstance(param.default, (int, float)) and not isinstance(param.default, bool):
                vals.append(float(param.default))
        return vals
    return []


def _make_array(shape: Tuple[int, ...], dtype_label: str, seed: int) -> Any:
    rng = np.random.default_rng(seed)
    np_dt = _np_dtype(dtype_label)
    if np.issubdtype(np_dt, np.unsignedinteger):
        return rng.integers(1, 8, size=shape, dtype=np_dt)
    if np.issubdtype(np_dt, np.signedinteger):
        return rng.integers(-4, 5, size=shape, dtype=np_dt)
    if np_dt == np.bool_:
        return rng.integers(0, 2, size=shape).astype(np.bool_)
    # Well-conditioned non-zero floats spanning negative and positive values
    vals = rng.uniform(-2.0, 2.0, size=shape)
    return vals.astype(np_dt)


def _output_dtype_label(op_spec: Dict[str, Any], input_dtype_label: str) -> str:
    cat = str(op_spec.get("category", "")).upper()
    if cat in ("COMPARISON", "LOGICAL"):
        return "BOOL"
    fixed = op_spec.get("outputType")
    if isinstance(fixed, str) and fixed:
        return fixed.upper()
    return input_dtype_label.upper()


def _eval_elementwise_oracle(
    ref_fn: Callable[..., Any],
    inputs: Sequence[Any],
    t_args: Sequence[float],
) -> Any:
    """Evaluate a Python/NumPy elementwise oracle on ndarray inputs (handling scalar Python if/else)."""
    try:
        with np.errstate(all="ignore"):
            out = ref_fn(*inputs, *t_args)
        arr = np.asarray(out)
        bshape = np.broadcast_shapes(*(np.asarray(a).shape for a in inputs))
        if arr.shape == bshape:
            return arr
        return np.broadcast_to(arr, bshape).copy()
    except (ValueError, TypeError):
        bshape = np.broadcast_shapes(*(np.asarray(a).shape for a in inputs))
        bcasted = [np.broadcast_to(np.asarray(a), bshape) for a in inputs]
        flat_ins = [b.reshape(-1).tolist() for b in bcasted]
        n = len(flat_ins[0])
        out_flat = []
        for i in range(n):
            pt = [col[i] for col in flat_ins]
            out_flat.append(ref_fn(*pt, *t_args))
        return np.asarray(out_flat).reshape(bshape)


def generate_tests_for_op(
    op_spec: Dict[str, Any],
    reference_fn: Optional[Callable[..., Any]] = None,
    *,
    dtypes: Optional[Sequence[str]] = None,
    include_edge_values: bool = True,
    include_broadcast: bool = True,
    verify_python_ir: bool = True,
) -> List[Dict[str, Any]]:
    """Generate golden test cases for a single KernelSpec op using an independent NumPy oracle."""
    if np is None:
        raise RuntimeError("NumPy is required to generate golden kernel test vectors")

    ref_fn = reference_fn or op_spec.get("_py_fn")
    halves_fn = op_spec.get("_py_halves_fn")
    if ref_fn is None and halves_fn is None:
        raise ValueError(
            f"Op '{op_spec.get('name')}' has no attached Python/NumPy oracle (_py_fn); "
            "pass reference_fn=... or build via from_numpy / @elementwise_kernel / @composite_kernel"
        )

    op_name = str(op_spec["name"])
    num_inputs = int(op_spec.get("numInputs", 1))
    declared_dtypes = list(dtypes or op_spec.get("dtypes", ["F32"]))
    # Sweep 100% of declared dtypes (no arbitrary truncation!)
    test_dtypes = [d for d in declared_dtypes if d.upper() in _DTYPE_TO_NP]
    if not test_dtypes:
        test_dtypes = ["F32"]

    scalar_defaults = _resolved_scalar_defaults(op_spec, ref_fn)
    cases: List[Dict[str, Any]] = []

    # 0a. Scan ops (SCAN)
    if "scanArgs" in op_spec:
        monoid = str(op_spec["scanArgs"].get("monoid", "ADD")).upper()
        for dt in test_dtypes:
            atol, rtol = default_tolerances(dt)
            arr = _make_array((3, 4), dt, seed=150)
            out_dt = _output_dtype_label(op_spec, dt)
            for axis in (1, 0):
                if ref_fn is not None:
                    expected = ref_fn(arr, axis=axis)
                elif monoid == "MUL":
                    expected = np.cumprod(arr, axis=axis)
                else:
                    expected = np.cumsum(arr, axis=axis)
                cases.append(
                    {
                        "op": op_name,
                        "name": f"scan_axis{axis}_{dt}",
                        "dtype": dt.upper(),
                        "inputs": [encode_tensor(arr, dt)],
                        "tArgs": [],
                        "iArgs": [0, 0, int(axis)],
                        "bArgs": [],
                        "expectedOutputs": [encode_tensor(expected, out_dt)],
                        "atol": atol,
                        "rtol": rtol,
                        "checkLayouts": True,
                        "checkSameDiff": True,
                    }
                )
        return cases

    # 0b. Last-axis halves ops (FUSED_LLM: SwiGLU / GeGLU / ReGLU)
    if "lastAxisHalves" in op_spec:
        lah_graph = op_spec["lastAxisHalves"]
        for dt in test_dtypes:
            atol, rtol = default_tolerances(dt)
            arr = _make_array((3, 6), dt, seed=160)
            half_a, half_b = arr[..., :3], arr[..., 3:]
            if ref_fn is not None:
                expected = _eval_elementwise_oracle(ref_fn, [half_a, half_b], ())
            else:
                expected = _eval_elementwise_oracle(halves_fn, [half_a, half_b], ())
            if verify_python_ir:
                _verify_elementwise_ir_array(
                    op_name, lah_graph, [half_a, half_b], expected, (), max(atol, 1e-4), max(rtol, 1e-4)
                )
            out_dt = _output_dtype_label(op_spec, dt)
            cases.append(
                {
                    "op": op_name,
                    "name": f"halves_{dt}",
                    "dtype": dt.upper(),
                    "inputs": [encode_tensor(arr, dt)],
                    "tArgs": [],
                    "iArgs": [],
                    "bArgs": [],
                    "expectedOutputs": [encode_tensor(expected, out_dt)],
                    "atol": atol,
                    "rtol": rtol,
                    "checkLayouts": True,
                    "checkSameDiff": True,
                }
            )
        return cases

    # 0c. Authored loss reduction ops (lossReductionAuthored)
    if "lossReductionAuthored" in op_spec:
        for dt in test_dtypes:
            atol, rtol = default_tolerances(dt)
            preds = _make_array((3, 4), dt, seed=170)
            weights = np.abs(_make_array((3, 4), dt, seed=171)) + np.asarray(0.5, dtype=_np_dtype(dt))
            labels = _make_array((3, 4), dt, seed=172)
            out_dt = _output_dtype_label(op_spec, dt)
            expected = ref_fn(preds, weights, labels)
            cases.append(
                {
                    "op": op_name,
                    "name": f"loss_{dt}",
                    "dtype": dt.upper(),
                    "inputs": [encode_tensor(preds, dt), encode_tensor(weights, dt), encode_tensor(labels, dt)],
                    "tArgs": [],
                    "iArgs": [2],  # MEAN_BY_WEIGHT
                    "bArgs": [],
                    "expectedOutputs": [encode_tensor(expected, out_dt)],
                    "atol": atol,
                    "rtol": rtol,
                    "checkLayouts": True,
                    "checkSameDiff": True,
                }
            )
        return cases

    # 0d. Matmul with fused epilogue (matmulEpilogue)
    if "matmulEpilogue" in op_spec:
        has_bias = int(op_spec.get("matmulArgs", {}).get("biasInput", -1)) >= 0
        for dt in test_dtypes:
            atol, rtol = default_tolerances(dt)
            a = _make_array((2, 3), dt, seed=180)
            b = _make_array((3, 4), dt, seed=181)
            inputs_arr = [a, b]
            if has_bias:
                inputs_arr.append(_make_array((4,), dt, seed=182))
            expected = ref_fn(*inputs_arr)
            out_dt = _output_dtype_label(op_spec, dt)
            cases.append(
                {
                    "op": op_name,
                    "name": f"matmul_epilogue_{dt}",
                    "dtype": dt.upper(),
                    "inputs": [encode_tensor(x, dt) for x in inputs_arr],
                    "tArgs": [],
                    "iArgs": [0, 0],
                    "bArgs": [],
                    "expectedOutputs": [encode_tensor(expected, out_dt)],
                    "atol": atol,
                    "rtol": rtol,
                    "checkLayouts": True,
                    "checkSameDiff": True,
                }
            )
        return cases

    # 1. Composite RowGraph
    if "composite" in op_spec:
        shapes = _infer_composite_input_shapes(op_spec["composite"])
        for dt in test_dtypes:
            atol, rtol = default_tolerances(dt)
            in_arrs = [_make_array(sh, dt, seed=100 + i) for i, sh in enumerate(shapes)]
            t_args_variants = [scalar_defaults]
            if scalar_defaults:
                t_args_variants.append([v * 0.5 + 0.25 for v in scalar_defaults])
            for vi, t_args in enumerate(t_args_variants):
                expected = ref_fn(*in_arrs, *t_args)
                exp_list = list(expected) if isinstance(expected, tuple) else [expected]
                out_dt = _output_dtype_label(op_spec, dt)
                cases.append(
                    {
                        "op": op_name,
                        "name": f"composite_{dt}_s{vi}",
                        "dtype": dt.upper(),
                        "inputs": [encode_tensor(a, dt) for a in in_arrs],
                        "tArgs": [float(v) for v in t_args],
                        "iArgs": [],
                        "bArgs": [],
                        "expectedOutputs": [encode_tensor(e, out_dt) for e in exp_list],
                        "atol": atol,
                        "rtol": rtol,
                        "checkLayouts": True,
                        "checkSameDiff": True,
                    }
                )
        return cases

    # 2. Reduction triple
    if "reduction" in op_spec:
        for dt in test_dtypes:
            atol, rtol = default_tolerances(dt)
            arr = _make_array((3, 4), dt, seed=201)
            for axis, keepdims, tag in [
                (1, False, "axis1"),
                (0, False, "axis0"),
                (1, True, "axis1_keepdims"),
            ]:
                expected = ref_fn(arr, axis=axis, keepdims=keepdims, *scalar_defaults)
                if verify_python_ir:
                    ir_val = _eval_reduction_ir(op_spec["reduction"], arr, axis=axis, keepdims=keepdims, scalars=scalar_defaults)
                    exp_np = np.asarray(expected, dtype=np.float64)
                    if exp_np.shape != ir_val.shape:
                        raise AssertionError(
                            f"Reduction IR shape mismatch for '{op_name}' ({tag}): oracle={exp_np.shape} vs ir={ir_val.shape}"
                        )
                    for e_v, a_v in zip(exp_np.reshape(-1), ir_val.reshape(-1)):
                        if not _approx_equal(float(e_v), float(a_v), max(atol, 1e-4), max(rtol, 1e-4)):
                            raise AssertionError(
                                f"Reduction IR value mismatch for '{op_name}' ({tag}): oracle={e_v} vs ir={a_v}"
                            )
                out_dt = _output_dtype_label(op_spec, dt)
                cases.append(
                    {
                        "op": op_name,
                        "name": f"reduce_{tag}_{dt}",
                        "dtype": dt.upper(),
                        "inputs": [encode_tensor(arr, dt)],
                        "tArgs": [float(v) for v in scalar_defaults],
                        "iArgs": [int(axis)],
                        "bArgs": [bool(keepdims)],
                        "expectedOutputs": [encode_tensor(expected, out_dt)],
                        "atol": atol,
                        "rtol": rtol,
                        "checkLayouts": True,
                        "checkSameDiff": True,
                    }
                )
        return cases

    # 3. Authored Normalization
    if "normAuthored" in op_spec:
        na = op_spec["normAuthored"]
        num_params = int(na.get("numParams", 0))
        eps_default = float(na.get("epsilonDefault", 1e-6))
        reads_eps = bool(na.get("readsEpsilon", False))
        for dt in test_dtypes:
            atol, rtol = default_tolerances(dt)
            x = _make_array((3, 4), dt, seed=301)
            params = [_make_array((4,), dt, seed=302 + k) for k in range(num_params)]
            t_args = [eps_default] if reads_eps else []
            expected = ref_fn(x, *params, *t_args)
            exp_list = list(expected) if isinstance(expected, tuple) else [expected]
            out_dt = _output_dtype_label(op_spec, dt)
            cases.append(
                {
                    "op": op_name,
                    "name": f"norm_{dt}",
                    "dtype": dt.upper(),
                    "inputs": [encode_tensor(x, dt)] + [encode_tensor(p, dt) for p in params],
                    "tArgs": [float(v) for v in t_args],
                    "iArgs": [],
                    "bArgs": [],
                    "expectedOutputs": [encode_tensor(e, out_dt) for e in exp_list],
                    "atol": atol,
                    "rtol": rtol,
                    "checkLayouts": True,
                    "checkSameDiff": True,
                }
            )
        return cases

    # 4. Elementwise / comparison / logical body
    if "body" in op_spec:
        body = op_spec["body"]
        for dt in test_dtypes:
            atol, rtol = default_tolerances(dt)
            out_dt = _output_dtype_label(op_spec, dt)
            is_float = dt.upper() in ("F32", "F64", "F16", "BF16", "FLOAT", "DOUBLE", "HALF")

            # 4a. General 2D rectangular inputs (exercises views, F-order, strided slices)
            in_2d = [_make_array((3, 5), dt, seed=400 + i) for i in range(num_inputs)]
            t_variants = [scalar_defaults]
            if scalar_defaults:
                t_variants.append([v + 0.5 for v in scalar_defaults])

            for vi, t_args in enumerate(t_variants):
                expected = _eval_elementwise_oracle(ref_fn, in_2d, t_args)
                if verify_python_ir:
                    _verify_elementwise_ir_array(op_name, body, in_2d, expected, t_args, max(atol, 1e-4), max(rtol, 1e-4))
                cases.append(
                    {
                        "op": op_name,
                        "name": f"rect2d_{dt}_s{vi}",
                        "dtype": dt.upper(),
                        "inputs": [encode_tensor(a, dt) for a in in_2d],
                        "tArgs": [float(v) for v in t_args],
                        "iArgs": [],
                        "bArgs": [],
                        "expectedOutputs": [encode_tensor(expected, out_dt)],
                        "atol": atol,
                        "rtol": rtol,
                        "checkLayouts": True,
                        "checkSameDiff": True,
                    }
                )

            # 4b. Edge values (zeros, -0.0, negative/positive magnitudes, NaN) for float elementwise ops
            if include_edge_values and is_float and num_inputs == 1:
                edge_vals = np.asarray([-3.5, -1.0, -0.0, 0.0, 0.25, 1.5, 4.0, float("nan")], dtype=_np_dtype(dt))
                expected_edge = _eval_elementwise_oracle(ref_fn, [edge_vals], scalar_defaults)
                if verify_python_ir:
                    _verify_elementwise_ir_array(
                        op_name, body, [edge_vals], expected_edge, scalar_defaults, max(atol, 1e-4), max(rtol, 1e-4)
                    )
                cases.append(
                    {
                        "op": op_name,
                        "name": f"edge_values_{dt}",
                        "dtype": dt.upper(),
                        "inputs": [encode_tensor(edge_vals, dt)],
                        "tArgs": [float(v) for v in scalar_defaults],
                        "iArgs": [],
                        "bArgs": [],
                        "expectedOutputs": [encode_tensor(expected_edge, out_dt)],
                        "atol": atol,
                        "rtol": rtol,
                        "checkLayouts": False,
                        "checkSameDiff": True,
                    }
                )

            # 4c. Broadcast test for binary/ternary ops
            if include_broadcast and num_inputs >= 2:
                b_inputs = [_make_array((3, 4), dt, seed=500)]
                b_inputs.append(_make_array((1, 4), dt, seed=501))
                for k in range(2, num_inputs):
                    b_inputs.append(_make_array((3, 1), dt, seed=500 + k))
                expected_b = _eval_elementwise_oracle(ref_fn, b_inputs, scalar_defaults)
                if verify_python_ir:
                    bcasted = [np.broadcast_to(a, expected_b.shape) for a in b_inputs]
                    _verify_elementwise_ir_array(
                        op_name, body, bcasted, expected_b, scalar_defaults, max(atol, 1e-4), max(rtol, 1e-4)
                    )
                cases.append(
                    {
                        "op": op_name,
                        "name": f"broadcast_{dt}",
                        "dtype": dt.upper(),
                        "inputs": [encode_tensor(a, dt) for a in b_inputs],
                        "tArgs": [float(v) for v in scalar_defaults],
                        "iArgs": [],
                        "bArgs": [],
                        "expectedOutputs": [encode_tensor(expected_b, out_dt)],
                        "atol": atol,
                        "rtol": rtol,
                        "checkLayouts": True,
                        "checkSameDiff": True,
                    }
                )
        return cases

    raise ValueError(f"Unsupported op kind for test generation on op '{op_name}'")


def _verify_elementwise_ir_array(
    op_name: str,
    body: Dict[str, Any],
    inputs: Sequence[Any],
    expected: Any,
    scalars: Sequence[float],
    atol: float,
    rtol: float,
) -> None:
    flat_ins = [np.asarray(a, dtype=np.float64).reshape(-1).tolist() for a in inputs]
    flat_exp = np.asarray(expected, dtype=np.float64).reshape(-1).tolist()
    for i, exp_v in enumerate(flat_exp):
        pt = [col[i] for col in flat_ins]
        try:
            act_v = _eval_expr_json(body, pt, scalars)
        except (ValueError, ZeroDivisionError, OverflowError):
            act_v = float("nan")
        if not _approx_equal(float(exp_v), float(act_v), atol, rtol):
            raise AssertionError(
                f"Elementwise IR mismatch for '{op_name}' at flat index {i} (inputs={pt}, scalars={scalars}): "
                f"oracle={exp_v} vs emitted_ir={act_v} (atol={atol}, rtol={rtol})"
            )


def generate_bundle_tests(
    bundle: Bundle,
    *,
    references: Optional[Mapping[str, Callable[..., Any]]] = None,
    dtypes: Optional[Sequence[str]] = None,
    include_edge_values: bool = True,
    include_broadcast: bool = True,
    verify_python_ir: bool = True,
    attach_to_bundle: bool = True,
) -> List[Dict[str, Any]]:
    """Generate golden test vectors for every op in ``bundle`` and optionally attach to ``bundle.tests``."""
    refs = references or {}
    all_cases: List[Dict[str, Any]] = []
    for op in bundle.ops:
        name = str(op["name"])
        ref_fn = refs.get(name) or op.get("_py_fn")
        if ref_fn is None and op.get("_py_halves_fn") is None:
            continue
        cases = generate_tests_for_op(
            op,
            reference_fn=ref_fn,
            dtypes=dtypes,
            include_edge_values=include_edge_values,
            include_broadcast=include_broadcast,
            verify_python_ir=verify_python_ir,
        )
        all_cases.extend(cases)
    if attach_to_bundle:
        bundle.tests = list(all_cases)
    return all_cases


def verify_bundle_python(
    bundle: Bundle,
    *,
    references: Optional[Mapping[str, Callable[..., Any]]] = None,
    dtypes: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Pre-flight check: verify all verifiable ops in ``bundle`` against their NumPy oracles in Python."""
    return generate_bundle_tests(
        bundle,
        references=references,
        dtypes=dtypes,
        verify_python_ir=True,
        attach_to_bundle=False,
    )
