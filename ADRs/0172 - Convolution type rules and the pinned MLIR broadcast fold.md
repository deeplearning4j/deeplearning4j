# ADR 0172: Convolution type rules and the pinned MLIR broadcast fold

## Status

Proposed (2026-11-12). Related: ADR-0161 (row type signatures), ADR-0164 (backend capability
certificates from vendor authority), ADR-0166 (type promotion as a join on `DataType`), ADR-0169
(KernelSpec rows for every declarable op). The "Landed with this ADR" list is what is in the tree;
everything else in the Decision section is still to do.

## Context

The convolution rows (`conv1d`, `conv2d`, `conv3dnew`, `deconv2d`, `deconv2d_tf`, `deconv3d`,
`depthwise_conv2d`, `sconv2d` and their gradients) kept producing per-backend dtype failures: a
lane declines a dtype the native op computes, or admits it and returns a different value. Four
separate causes were measured on the CPU artifact. None of them is specific to convolution; the
convolution family is where all four showed up together.

### 1. Three hand-kept type lists per op

An op's dtype contract is written three times and nothing derives one from another:

1. the `DECLARE_TYPES` descriptor (what `validateDataTypes` accepts);
2. the kernel's `BUILD_*_SELECTOR` type list and its shape function (what the kernel computes);
3. the lane and catalog gates (what a KernelSpec lane admits).

For the convolution family they disagree. The shape functions type the forward output as
`helpers::matmulOutputType(input, weights)` (FLOAT32 for the quantized pair), so a uniform-integer
call returns that integer type, and the kernels run it. The descriptors still say weights are
`{ALL_FLOATS}` and outputs are `{ALL_FLOATS}`.

### 2. Validation depends on the route

`DeclarableOp::execute` skips `validateDataTypes` when the block carries a shape-function override,
which is the Java eager path. A nested `op.execute(...)` and the DSP bound-tuple admission do
validate. The same call is therefore accepted or refused by route. Measured with a uniform-type
eager probe (187 compared cells):

| Rows | Uniform integer types | Why |
|---|---|---|
| `conv2d`, `depthwise_conv2d`, `deconv2d`, `sconv2d` | same-type output, correct; INT8 is the quantized pair and writes FLOAT32 | descriptor never consulted |
| `conv3dnew`, `deconv3d`, `deconv2d_tf` | same-type output, correct | descriptor never consulted |
| `conv2d_bp`, `conv2d_input_bp`, `conv3dnew_bp`, `depthwise_conv2d_bp`, `sconv2d_bp` | same-type output, correct | descriptor never consulted |
| `conv1d`, `conv1d_bp`, `deconv2d_bp`, `deconv3d_bp` | throw | they nest `conv2d` / `conv2d_bp` / `conv3dnew` through `execute`, which validates the nested descriptor |

Integer arithmetic wraps in its own type. Two `conv3dnew_bp` cells (INT8, UINT8) differed from a
DOUBLE reference only because the reference saturates on the cast back (`168 + 144 = 312` is `56`
in UINT8, `255` after a saturating cast); the native value is the contract.

### 3. The census samples what the output descriptor allows

The coverage census enumerates, per row, the dtypes the op's output descriptor allows. A row whose
outputs are `{ALL_FLOATS}` has no integer cells at all, so an integer contract the kernel supports
is neither admitted, declined nor compared anywhere. `deconv2d_tf` (`{ALL_FLOATS, ALL_INTS}`) is
the only gradient-shaped convolution row with integer cells, which is how the missing
uniform-integer gradient schedule was found.

### 4. A compiler defect read as a dtype defect

Triton-CPU returned wrong values for forward `conv2d` and `conv3dnew` with integer or BOOL data
and floating weights (17 cells), and correct values for floating data. The dtype only selects the
code path: with a `(left, right, accumulator)` CONTRACT tuple the GEMM is emitted as the contract
primitive, otherwise it is expanded to a loop. In the expanded form, under the channel-first
transposed orientation, the patch tile is

```
tt.reshape [n,1] -> [1,n,1];  tt.broadcast -> [m,n,1];  tt.reshape -> [m,n]
```

which triton-cpu lowers one to one to `vector.shape_cast`, `vector.broadcast`, `vector.shape_cast`.
The pinned MLIR canonicalizer pattern `ShapeCastBroadcastFolder`
(`mlir/lib/Dialect/Vector/IR/VectorOps.cpp`) folds `shape_cast(broadcast(x))` into `broadcast(x)`
whenever `x` is broadcastable to the `shape_cast` result. `shape_cast` keeps row-major element
order, so the two are equal only when every non-unit dimension of `x` keeps its stride:

```
%b = vector.broadcast %x : vector<4x1xf32> to vector<4x4x1xf32>   ; b[i][j][0] = x[j][0]
%c = vector.shape_cast %b : vector<4x4x1xf32> to vector<4x4xf32>  ; c[i][j]    = x[j][0]
```

was rewritten to `vector.broadcast %x : vector<4x1xf32> to vector<4x4xf32>`, which is `x[i][0]`.
The emitted TTIR was correct and the LLIR was not. Both pinned LLVM commits carry the fold
(`20902f0b` for the CPU compiler, `f6ded0be` for GPU/Vulkan/TPU); upstream has since added a
per-dimension stride check.

### 5. A recipe bump that did not rebuild

`setup_triton` records the package root it selected in the cache variable
`SD_TRITON_MANAGED_LLVM_ROOT` so `FindMLIR.cmake` can consume it. The same variable is how a
release worker injects a package it restored, and an injected package is accepted without its
`.sd-<recipe>` marker. On every reconfigure of an existing build tree the function therefore read
its own in-tree install back as an injected package, and a managed-LLVM recipe revision bump never
rebuilt the package in an incremental tree. The first build after the patch above reused the
unpatched package for that reason.

## Decision

### Convolution type rule

One statement, shared by the descriptor, the shape function, the Java `calculateOutputDataTypes`
and the lane schedule:

- **Forward**: output type is FLOAT32 for the quantized pair (UINT8 or INT8 data with INT8
  weights, int32 accumulation), otherwise `helpers::matmulOutputType(data, weights)`: the floating
  type of an integer/floating pair, the wider of a floating pair, the integer type of a uniform
  integer pair. `conv3dnew` and `deconv3d` have no quantized pair.
- **Gradients**: every gradient output has `gradO`'s type. The data's type is the data's alone; an
  integer or BOOL input does not share it with its gradient.
- **Columns**: `im2col` / `col2im` read and write one type, so a column temporary takes the type of
  the array it is built from (the product type forward, `gradO`'s type backward).

### Descriptors follow the rule

The descriptor is widened to what the shape function and kernels already compute, never narrowed:
data `ANY`; weights, bias and `gradO` `{ALL_FLOATS, ALL_INTS}`; outputs `{ALL_FLOATS, ALL_INTS}`.
`conv1d` nests `conv2d`, so its shape function and `Conv1D.calculateOutputDataTypes` take the
quantized-pair rule with it. Once the outputs are widened the census samples the integer cells and
every lane has to state a verdict for them.

### Lane schedules admit by the rule

A convolution schedule is admitted for one floating type or one integer type across its operands;
anything else declines with the operand types in the reason. The schedule does not carry its own
list of types.

### Compiler defects are fixed in the compiler package

The managed LLVM/MLIR package is patched at download time
(`libnd4j/cmake/patch_external_llvm_coexistence.cmake`) with the upstream stride check, and every
LLVM recipe revision moves so no cached package without the fix can be reused. The emitter is not
changed to avoid the pattern: any other expanded tile with the same shape would hit it again.

A managed-LLVM root equal to the build tree's own install directory (`triton_cpu_llvm_install`,
`triton_llvm_install`, `tllvm_mwv_install`) is not an injected package: its recipe marker decides
whether it is reused. A root outside the build tree keeps the injected behaviour the release
workers rely on.

### Parity harness

- An integer-output, non-pooling convolution cell is compared raw-bit exact.
- A lane's environment is applied for the cell and restored afterwards.
- A magnitude reference for a negative integer operand is taken in DOUBLE.

## Consequences

- The LLVM recipe bump rebuilds the managed LLVM package once per build tree (CPU, CUDA,
  cuda-cudnn, TPU), 30-45 minutes each, at that tree's next configure. The Triton compiler recipe
  does not move: one MLIR source body changes and no header.
- Widening the output descriptors adds integer cells to the census and the parity sweep for every
  lane on these rows. Lanes without an integer convolution (the vendor primitives) must decline
  them from their own capability record, not from a list in the row.
- `deconv2d` INT8 on the compiled lanes still declines ("a quantized transposed convolution is not
  scheduled yet"), and `deconv2d_tf` with BOOL data declines on the lanes while the native op
  returns FLOAT. Both stay open.

## Landed with this ADR

- `libnd4j/include/graph/kernelspec/impl/ConvolutionSchedule.cpp`: gradient and forward schedules
  admit one integer type for every operand. `deconv2d_tf` INT16/INT32/INT64/UINT8/UINT16/UINT32/
  UINT64 moved from DECLINE to CENTRAL_TYPED_ADMISSION on cpu_mlir, mlx and triton, and those 28
  cells are bit-exact in the lane-row parity sweep.
- `libnd4j/cmake/patch_external_llvm_coexistence.cmake`: `SD_SHAPE_CAST_BROADCAST_STRIDES_V1`
  stride check for `ShapeCastBroadcastFolder`. The patch applies to both pinned snapshots, changes
  only the anchored span, is a no-op on a second run, and both patched files pass a syntax check
  against their installed headers.
- `libnd4j/cmake/Dependencies.cmake`: LLVM recipe revisions `managed-llvm-patches-v13` / `-v17`
  and `managed-llvm-mingw-vulkan-static-v2`; the in-tree root is no longer read as injected.
- `platform-tests`: `KernelCatalogComparison` (raw-bit comparison for integer convolution outputs,
  DOUBLE magnitude reference), `ConvGemmLaneParityTest` (lane environment applied and restored).

## Verification

CPU artifact, 2026-11-12, after the managed LLVM/MLIR package was rebuilt under recipe
`managed-llvm-patches-v13`:

- the installed `mlir-opt --canonicalize` keeps `broadcast 4x1 -> 4x4x1` followed by
  `shape_cast -> 4x4`, and still folds the case whose strides agree;
- `KernelSpecCatalogConsistencyTest#catalogRegistrationHasNoIssues`: 0 issues;
- `KernelSpecLaneRowParityTest`, rows `conv2d` and `conv3dnew`, Triton lane: 26 cells, 0 failures.
  17 of them failed before the rebuild (integer and BOOL data beside floating weights).

The first build after the recipe bump reused the unpatched package (Context 5); the second failed
in the download step because the pinned archive's hash had drifted and was re-measured.

## Not done yet

- Descriptor widening for the convolution rows and the `conv1d` quantized-pair rule. It waits on
  the sweep sampling one cell per (dtype, matching signature): the row sweep binds one operand
  tuple per dtype, and a sibling operand keeps the swept dtype whenever the descriptor admits it,
  even when the matching signature's mask excludes it. Today that leaves integer data beside
  floating weights unsampled on `depthwise_conv2d`, `sconv2d` and `deconv2d`, leaves the UINT8 x
  INT8 quantized pair unsampled on every row, and would turn `conv2d`'s integer cells from
  integer x floating into integer x integer the moment its weights descriptor is widened. The
  operand-dtype census (`OperandTypeSample.h`) checks admission for one retyped operand; it does
  not compare values.
- BOOL weights: every uniform-BOOL call throws in the kernel type list except `deconv2d_tf`.
- Integer data with HALF or BFLOAT16 weights: the native path casts the data to the weights' type
  before the product and the lane widens it to FLOAT32; not yet compared.
- CUDA, cuda-cudnn and TPU trees have not been rebuilt against the patched package.
