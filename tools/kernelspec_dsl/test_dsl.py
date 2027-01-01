# Copyright (c) Eclipse Deeplearning4j
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Python / NumPy -> KernelSpec JSON v1 DSL compiler."""

from __future__ import annotations

import json
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from tools.kernelspec_dsl import (
    Bundle,
    NormPass,
    composite_kernel,
    const,
    elementwise_kernel,
    from_numpy,
    input_var,
    loss_kernel,
    norm_kernel,
    reduction_kernel,
    scalar_param,
    select,
    sigmoid,
)


class KernelSpecDslTest(unittest.TestCase):
    def test_numpy_ufuncs_and_cse_let_hoisting(self) -> None:
        if np is None:
            self.skipTest("NumPy not installed")

        @elementwise_kernel("dsl_gelu_fast", dtypes=("F32", "F64"))
        def fast_gelu(x, k=1.702):
            s = np.exp(-k * x)
            sig = 1.0 / (1.0 + s)
            # Use sig twice to verify CSE hoisting into 'let'
            return x * sig + 0.0 * sig

        bundle = Bundle("dsl-test-numpy", [fast_gelu])
        bundle.verify_elementwise("dsl_gelu_fast", [[-2.0, -0.5, 0.0, 1.0, 2.5]], scalars=[1.702])
        body = bundle.to_dict()["ops"][0]["body"]
        self.assertIn("let", body, "repeated subexpression should be hoisted into 'let'")

    def test_numpy_where_and_clip_override(self) -> None:
        if np is None:
            self.skipTest("NumPy not installed")

        @elementwise_kernel("elu", override="math")
        def leaky_clip(x, alpha=0.2):
            clipped = np.clip(x, -5.0, 5.0)
            return np.where(clipped >= 0.0, clipped, alpha * clipped)

        bundle = Bundle("dsl-override-elu", [leaky_clip])
        bundle.verify_elementwise("elu", [[-10.0, -2.0, 0.0, 3.0, 9.0]], scalars=[0.2])
        op = bundle.to_dict()["ops"][0]
        self.assertEqual(op["override"], "math")

    def test_reduction_and_norm_and_loss_and_composite(self) -> None:
        red = reduction_kernel(
            "dsl_l2_sq",
            init=lambda: const(0.0),
            combine=lambda acc, x: acc + x * x,
            finalize=lambda acc, count: acc / count,
        )
        self.assertEqual(red["category"], "REDUCTION")
        self.assertEqual(red["reduction"]["finalize"]["op"], "DIV")

        rms = norm_kernel(
            "dsl_rms",
            num_params=1,
            passes=[
                NormPass(
                    "SUM",
                    map_expr=input_var(0) * input_var(0),
                    finalize_expr=input_var(0) / input_var(1),
                )
            ],
            epilogue=input_var(0) / ((input_var(1) + scalar_param(0)) ** 0.5) * input_var(2),
        )
        self.assertEqual(rms["normAuthored"]["numParams"], 1)

        mse = loss_kernel(
            "dsl_mse",
            element=lambda p, l: (p - l) * (p - l),
            d_pred=lambda p, l: 2.0 * (p - l),
        )
        self.assertEqual(mse["lossReductionAuthored"]["outputCount"], 1)

        @composite_kernel("dsl_scaled_lora", rank=2)
        def scaled_lora(x, w, a, b, scale=1.0):
            return (x @ w) + ((x @ a) @ b) * scale

        nodes = scaled_lora["composite"]["nodes"]
        self.assertEqual([n["row"] for n in nodes], ["matmul", "matmul", "matmul", "mul_scalar", "add"])
        self.assertEqual(nodes[-1]["result"], {"output": 0})

        bundle = Bundle("full-dsl-bundle", [red, rms, mse, scaled_lora])
        parsed = json.loads(bundle.to_json())
        self.assertEqual(parsed["schemaVersion"], 1)
        self.assertEqual(len(parsed["ops"]), 4)

    def test_from_numpy_auto_elementwise_reduction_and_composite(self) -> None:
        if np is None:
            self.skipTest("NumPy not installed")

        def mish_np(x):
            return x * np.tanh(np.log1p(np.exp(x)))

        def clamp_ternary_np(x, lo=-1.0):
            return x if (x >= lo and x <= 2.0) else (lo if x < lo else 2.0)

        def rms_reduce_np(x, axis=None, keepdims=False):
            return np.sqrt(np.mean(x * x, axis=axis, keepdims=keepdims))

        def lora_np(x, w, a, b, scale=0.5):
            return (x @ w) + ((x @ a) @ b) * scale

        mish_spec = from_numpy(mish_np, name="np_mish")
        clamp_spec = from_numpy(clamp_ternary_np, name="np_clamp_ternary")
        rms_spec = from_numpy(rms_reduce_np, name="np_rms_reduce")
        lora_spec = from_numpy(lora_np, name="np_lora")

        bundle = Bundle("from-numpy-bundle", [mish_spec, clamp_spec, rms_spec, lora_spec])
        bundle.verify_elementwise("np_mish", [[-2.0, -0.5, 0.0, 1.0, 2.5]])
        bundle.verify_elementwise("np_clamp_ternary", [[-3.0, -1.0, 0.5, 2.0, 5.0]], scalars=[-1.0])

        self.assertEqual(rms_spec["category"], "REDUCTION")
        self.assertEqual(rms_spec["reduction"]["finalize"]["op"], "SQRT")
        self.assertEqual(rms_spec["reduction"]["finalize"]["args"][0]["op"], "DIV")
        self.assertEqual([n["row"] for n in lora_spec["composite"]["nodes"]],
                         ["matmul", "matmul", "matmul", "mul_scalar", "add"])
        for n in lora_spec["composite"]["nodes"][:3]:
            self.assertEqual(n["iArgs"], [0, 0])

    def test_example_bundle_matches_java_test_fixture(self) -> None:
        if np is None:
            self.skipTest("NumPy not installed")
        from pathlib import Path
        from tools.kernelspec_dsl.examples.numpy_kernels import BUNDLE

        fixture = Path("platform-tests/src/test/resources/kernelspec/numpy_dsl_bundle.json")
        self.assertTrue(fixture.is_file(), f"missing fixture {fixture}")
        self.assertEqual(json.loads(fixture.read_text(encoding="utf-8")), BUNDLE.to_dict())
        self.assertGreaterEqual(len(BUNDLE.tests), 10, "expected golden test vectors across all 4 ops")

    def test_python_kernel_tester_catches_buggy_ir(self) -> None:
        if np is None:
            self.skipTest("NumPy not installed")
        from tools.kernelspec_dsl import verify_bundle_python

        def square_plus_one(x):
            return x * x + 1.0

        spec = from_numpy(square_plus_one, name="buggy_square_plus_one", dtypes=("F32",))
        # Deliberately corrupt the emitted IR (change +1.0 to +2.0)
        spec["body"] = {"op": "ADD", "args": [{"op": "MUL", "args": [{"input": 0}, {"input": 0}]}, {"const": 2.0}]}
        bad_bundle = Bundle("buggy-test", [spec])
        with self.assertRaises(AssertionError):
            verify_bundle_python(bad_bundle)

        def bad_rms(x, axis=None, keepdims=False):
            return np.sqrt(np.mean(x * x, axis=axis, keepdims=keepdims))

        red_spec = from_numpy(bad_rms, name="buggy_rms", dtypes=("F32",))
        # Deliberately drop the SQRT from finalize
        red_spec["reduction"]["finalize"] = {"op": "DIV", "args": [{"input": 0}, {"input": 1}]}
        bad_red_bundle = Bundle("buggy-red-test", [red_spec])
        with self.assertRaises(AssertionError):
            verify_bundle_python(bad_red_bundle)

    def test_extended_op_families_and_numpy_ufuncs(self) -> None:
        if np is None:
            self.skipTest("NumPy not installed")
        from tools.kernelspec_dsl import (
            last_axis_halves_kernel,
            matmul_epilogue_kernel,
            position_bias_kernel,
            scan_kernel,
            shape_mapped_kernel,
            input_last_axis_at,
            output_coord,
        )

        # 1. Extended NumPy ufuncs (hypot, logaddexp, copysign, sinc, degrees)
        def ext_math(a, b):
            return np.hypot(a, b) + np.logaddexp(a, b) + np.copysign(a, b)

        ext_spec = from_numpy(ext_math, name="np_ext_math", dtypes=("F32", "F64"))
        b_ext = Bundle("ext-math", [ext_spec])
        from tools.kernelspec_dsl import verify_bundle_python
        cases = verify_bundle_python(b_ext)
        self.assertGreaterEqual(len(cases), 4)

        # 2. Auto scan detection from np.cumsum / np.cumprod
        def cs(x, axis=-1):
            return np.cumsum(x, axis=axis)

        cs_spec = from_numpy(cs, name="np_cs", dtypes=("F32", "I32"))
        self.assertEqual(cs_spec["category"], "SCAN")
        self.assertEqual(cs_spec["scanArgs"]["monoid"], "ADD")

        # 3. Auto multi-pass LayerNorm detection via from_numpy
        def ln_np(x, gain, bias, eps=1e-5):
            mu = np.mean(x, axis=-1, keepdims=True)
            v = np.var(x, axis=-1, keepdims=True)
            return (x - mu) / np.sqrt(v + eps) * gain + bias

        ln_spec = from_numpy(ln_np, name="np_ln")
        self.assertEqual(ln_spec["category"], "NORMALIZATION")
        self.assertEqual(ln_spec["normAuthored"]["numParams"], 2)
        self.assertGreaterEqual(len(ln_spec["normAuthored"]["program"]["passes"]), 2)

        # 4. lastAxisHalves, matmulEpilogue, positionBias, shapeMapped builders
        @last_axis_halves_kernel("dsl_swiglu_test")
        def swiglu(g, u):
            return g * sigmoid(g) * u

        self.assertEqual(swiglu["category"], "FUSED_LLM")
        self.assertIn("lastAxisHalves", swiglu)

        @matmul_epilogue_kernel("dsl_gemm_relu", bias_input=2)
        def gemm_relu(prod, bias):
            return np.maximum(prod + bias, 0.0)

        self.assertEqual(gemm_relu["matmulExpansion"], "GEMM")
        self.assertEqual(gemm_relu["matmulArgs"]["biasInput"], 2)

        @position_bias_kernel("dsl_alibi")
        def alibi(score, head, dist, heads):
            return score - dist * (head + 1.0) / heads

        self.assertEqual(alibi["category"], "FUSED_ATTENTION")
        self.assertIn("positionBias", alibi)

        @shape_mapped_kernel("dsl_crelu_like", last_axis_scale_num=2, last_axis_scale_den=1)
        def crelu_like():
            c = output_coord(-1)
            return input_last_axis_at(0, c)

        self.assertEqual(crelu_like["category"], "SHAPE_MAPPED_ELEMENTWISE")
        self.assertEqual(crelu_like["lastAxisScaleNum"], 2)

    def test_per_backend_tuning_pack_emits_schema_v2(self) -> None:
        from tools.kernelspec_dsl import tuning_rule

        pack = (
            Bundle("py-tuning-pack-v1")
            .set_compatibility(backends=["cuda", "vulkan"], min_dl4j_version="1.0.0")
            .add_tuning(
                tuning_rule(
                    "cuda-triton-fast",
                    match={
                        "backend": "triton",
                        "device": "*RTX*",
                        "computeCap": "sm_80+",
                        "op": "tanh",
                        "dtype": ["F32", "F16"],
                    },
                    lanes=["triton", "nvrtc"],
                    triton={"positionsPerProgram": 512, "numWarps": 4, "numStages": 3, "tileK": 64},
                )
            )
            .add_tuning(
                tuning_rule(
                    "vulkan-v3d-safe",
                    match={
                        "backend": "vulkan",
                        "vendorId": "0x14e4",
                        "maxSubgroupSize": 16,
                        "category": "CONVOLUTION",
                    },
                    vulkan={
                        "preferredWorkgroupSize": 64,
                        "maxFusedOps": 3,
                        "maxFusedExprWeight": 5,
                        "vecWidth": 4,
                        "convTileTier": 0,
                        "convWPack": True,
                    },
                )
            )
        )
        obj = pack.to_dict()
        self.assertEqual(obj["schemaVersion"], 2)
        self.assertNotIn("ops", obj)
        self.assertEqual(obj["compatibility"]["minDl4jVersion"], "1.0.0")
        self.assertEqual(obj["compatibility"]["backends"], ["cuda", "vulkan"])
        self.assertEqual(len(obj["tunings"]), 2)
        self.assertEqual(obj["tunings"][0]["match"]["computeCap"], "sm_80+")
        self.assertEqual(obj["tunings"][0]["triton"]["numWarps"], 4)
        self.assertEqual(obj["tunings"][1]["match"]["vendorId"], "0x14e4")
        self.assertEqual(obj["tunings"][1]["vulkan"]["convWPack"], True)

    def test_rewrite_and_policy_pack_emits_schema_v2(self) -> None:
        from tools.kernelspec_dsl import policy_rule, rewrite_rule

        pack = (
            Bundle("py-rewrite-policy-pack")
            .add_policy(
                policy_rule(
                    "deny-capture-op",
                    match={"backend": "cuda", "op": "tanh"},
                    allow_graph_capture=False,
                    force_compute_precision="F32",
                    workspace_budget_mb=4,
                )
            )
            .add_rewrite(
                rewrite_rule(
                    "fuse-swish",
                    nodes=[
                        {"var": "s", "op": "sigmoid", "inputs": ["$x"]},
                        {"var": "m", "ops": ["multiply", "mul"], "inputs": ["$x", "s"]},
                    ],
                    root="m",
                    replace_op="silu",
                    replace_inputs=["$x"],
                    dtypes=["F32", "F16"],
                )
            )
        )
        obj = pack.to_dict()
        self.assertEqual(obj["schemaVersion"], 2)
        self.assertEqual(obj["policies"][0]["policy"]["allowGraphCapture"], False)
        self.assertEqual(obj["policies"][0]["policy"]["forceComputePrecision"], "F32")
        self.assertEqual(obj["rewrites"][0]["replace"]["op"], "silu")


if __name__ == "__main__":
    unittest.main()
