# Copyright (c) Eclipse Deeplearning4j
# SPDX-License-Identifier: Apache-2.0
"""Example NumPy functions compiled automatically to KernelSpec SideLoader JSON v1."""

from __future__ import annotations

import numpy as np

from tools.kernelspec_dsl import (
    Bundle,
    from_numpy,
    generate_bundle_tests,
    last_axis_halves_kernel,
    sigmoid,
)


def numpy_mish(x):
    return x * np.tanh(np.log1p(np.exp(x)))


def numpy_clamp_ternary(x, lo=-1.0):
    return x if (x >= lo and x <= 2.0) else (lo if x < lo else 2.0)


def numpy_rms_reduce(x, axis=None, keepdims=False):
    return np.sqrt(np.mean(x * x, axis=axis, keepdims=keepdims))


def numpy_cumsum(x, axis=-1):
    return np.cumsum(x, axis=axis)


def numpy_rms_norm(x, gain, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * gain


@last_axis_halves_kernel(
    "dsl_np_swiglu_v1",
    dtypes=("F32", "F64"),
    reference_fn=lambda a, b: (a / (1.0 + np.exp(-a))) * b,
)
def numpy_swiglu_halves(gate, up):
    return (gate * sigmoid(gate)) * up


def numpy_lora_linear(x, w, a, b, scale=0.5):
    return (x @ w) + ((x @ a) @ b) * scale


BUNDLE = Bundle(
    "numpy-dsl-example-bundle",
    [
        from_numpy(numpy_mish, name="dsl_np_mish_v1", dtypes=("F32", "F64", "F16", "BF16")),
        from_numpy(numpy_clamp_ternary, name="dsl_np_clamp_v1", dtypes=("F32", "F64")),
        from_numpy(numpy_rms_reduce, name="dsl_np_rms_reduce_v1", dtypes=("F32", "F64")),
        from_numpy(numpy_cumsum, name="dsl_np_cumsum_v1", dtypes=("F32", "F64", "I32", "I64")),
        from_numpy(numpy_rms_norm, name="dsl_np_rmsnorm_v1", dtypes=("F32", "F64")),
        numpy_swiglu_halves,
        from_numpy(numpy_lora_linear, name="dsl_np_lora_v1", dtypes=("F32", "F64"), rank=2),
    ],
)
generate_bundle_tests(BUNDLE)
