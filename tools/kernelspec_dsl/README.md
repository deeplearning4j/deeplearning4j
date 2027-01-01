# KernelSpec Math DSL & NumPy Converter

Author custom DL4J ops and surgical math overrides in plain Python / NumPy and compile them directly into JSON v1 bundles consumed by `KernelSpecSideLoader` (C++ & Java). Every loaded op lowers through the single meta-emitter dispatcher (`RowDispatch`) across all lowering lanes with zero backend-specific code.

## Quick Start

```python
import numpy as np
from tools.kernelspec_dsl import Bundle, NormPass, from_numpy, input_var, norm_kernel, scalar_param

# 1. Plain NumPy elementwise op (ufuncs + Python ternary/and/or rewritten via AST)
def custom_mish(x):
    return x * np.tanh(np.log1p(np.exp(x)))

# 2. Surgical math override of an in-tree op (in-tree default restored on unload/reset)
def fast_gelu(x, k=1.702):
    return x / (1.0 + np.exp(-k * x))

# 3. NumPy reduction (auto-decomposed into init / combine / finalize)
def rms_reduce(x, axis=None, keepdims=False):
    return np.sqrt(np.mean(x * x, axis=axis, keepdims=keepdims))

# 4. Composite RowGraph via NumPy @ / + / *
def scaled_lora(x, w, a, b, scale=1.0):
    return (x @ w) + ((x @ a) @ b) * scale

# 5. Authored normalization (multi-pass + epilogue)
custom_rms = norm_kernel(
    "custom_rms",
    num_params=1,
    passes=[NormPass("SUM", map_expr=input_var(0) * input_var(0), finalize_expr=input_var(0) / input_var(1))],
    epilogue=input_var(0) / ((input_var(1) + scalar_param(0)) ** 0.5) * input_var(2),
)

BUNDLE = Bundle("my-custom-ops", [
    from_numpy(custom_mish, name="custom_mish"),
    from_numpy(fast_gelu, name="gelu", override="math"),
    from_numpy(rms_reduce, name="rms_reduce"),
    from_numpy(scaled_lora, name="scaled_lora"),
    custom_rms,
])
BUNDLE.verify_elementwise("custom_mish", [[-2.0, -0.5, 0.0, 1.0, 2.5]])
BUNDLE.save("my_custom_ops.json")
```

## CLI Compilation & Golden Test Generation

```bash
# Compile NumPy functions and embed verified golden test vectors
python3 -m tools.kernelspec_dsl.cli tools/kernelspec_dsl/examples/numpy_kernels.py \
  -o my_custom_ops.json --with-tests

# Or write test vectors to a separate file
python3 -m tools.kernelspec_dsl.cli my_ops.py -o my_custom_ops.json --tests-out my_custom_ops.test.json
```

## Verifying Kernels Before Loading (`KernelSpecTester`)

`KernelSpecTester` sweeps 100% of declared dtypes across all op families (elementwise, reductions, scans, authored normalizations, last-axis halves, losses, matmul epilogues, and `RowGraph` composites) and checks every op against independent golden test vectors:
- **Eager execution** (`ReferenceLaneHarness` / `Nd4j.exec`)
- **SameDiff DSP (`AUTO`)** AND **every admitted lowering lane individually** (`CheckMode.LOWERING_LANE`: `TRITON`, `OPENVINO`, `ONEDNN`, `MLX`, `NVRTC_JIT`, `PTX_JIT`, `VULKAN`, `LEVEL_ZERO`, etc.)
- **Memory-layout & view safety**: F-order (`dup('f')`) and 2x non-contiguous strided views over poison-filled buffers
- **NaN / ±Inf handling**, **in-tree override restoration**, and **live lane admission census**

## Supported Op Families

- `from_numpy(fn)` auto-lowers plain Python/NumPy functions for elementwise ufuncs + AST ternary/`and`/`or`/`not`, reductions (`np.sum`/`mean`/`prod`/`max`/`min`), scans (`np.cumsum`/`cumprod`), multi-pass normalizations (`keepdims=True` `mean`/`var`/`std`), and `@`/`np.matmul` `RowGraph` composites.
- Explicit builders for every remaining `KernelSpec` surface: `scan_kernel`, `norm_kernel`, `loss_kernel`, `last_axis_halves_kernel`, `matmul_epilogue_kernel`, `conv_epilogue_kernel`, `rotation_kernel`, `position_bias_kernel`, `shape_mapped_kernel`, and `composite_kernel` / `RowGraphBuilder`.

- **Dry-run verify (unloads after checking):**
  ```java
  KernelSpecVerificationReport report = KernelSpecTester.verifyBundleFile(Path.of("my_custom_ops.json"));
  report.throwIfFailed();
  ```
- **Transactional load-and-verify (auto-rolls back on any failure):**
  ```java
  KernelSpecVerificationReport report = KernelSpecSideLoader.loadVerified(
      Path.of("my_custom_ops.json"), null);
  ```
- **Command-line verifier:**
  ```bash
  java ... org.nd4j.linalg.api.ops.contract.KernelSpecTester --bundle my_custom_ops.json
  ```

## Loading into DL4J

- **Environment variable (auto-loaded at startup after in-tree defaults):**
  ```bash
  SD_CUSTOM_KERNELS_PATH=/path/to/my_custom_ops.json
  ```
  Supports colon-separated (`:` on Unix, `;` on Windows) files or directories of `*.json` files.
- **Java runtime API:**
  ```java
  KernelSpecSideLoader.loadFromFile(Path.of("/path/to/my_custom_ops.json"));
  INDArray[] out = Nd4j.exec(DynamicCustomOp.builder("custom_mish").addInputs(x).build());
  KernelSpecSideLoader.unloadBundle("my-custom-ops"); // restores in-tree defaults
  ```
