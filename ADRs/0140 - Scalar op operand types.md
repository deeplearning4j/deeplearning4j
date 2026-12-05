# ADR 0140: Scalar op operand types

## Status

Accepted (2026-10-15).

## Context

The native scalar kernels (`execScalar`, `execScalarTad`, `execScalarBool`,
`execScalarBoolTad`, `execScalarInt`) select one instantiation on x's data type
(`BUILD_SINGLE_SELECTOR_THRICE`) and read x, the scalar operand and, for a scalar
op, z through that one storage type. An operand of any other type had its bytes
reinterpreted: a DOUBLE output written by a FLOAT instantiation, an INT scalar
read as FLOAT.

The callers did not guard against this, and some built the mismatch themselves:

- The Java scalar ops stored a scalar value in x's type (`BaseScalarOp`,
  `BaseScalarBoolOp`), so a fractional value against an integer x lost its
  fraction before any kernel ran. `intArr.add(0.5)` allocated a DOUBLE output
  (`Shape.pickPairwiseDataType`) and added 0. `intArr.eq(0.5)` compared with 0.
- The executioners cast the scalar to x's type (CUDA, Vulkan) and handed a z of
  another type straight to the kernel.
- The native callers (`NDArray::applyScalarArr`, `LegacyScalarOp`,
  `LegacyScalarBoolOp`) cast the scalar to x's type, narrowing a wider scalar.

## Decision

### The kernels accept one storage type

The native executors fail closed on CPU and CUDA:

- `execScalar` requires x, the scalar and z to share one type;
- `execScalarInt` requires one shared integer type;
- `execScalarBool` requires x and the scalar to share one type and z to be BOOL.

Vulkan executes scalar ops through its typed descriptor executor and gets the
same operands from the same Java helper.

### Callers convert to a compute type that narrows no operand

The rules live in one place per language:

- C++: `libnd4j/include/array/ScalarOperandTypes.h` (`sd::scalar_operands`), used
  by `NDArray::applyScalarArr` and the legacy scalar ops;
- Java: `ScalarKernelOperands` (`org.nd4j.linalg.api.ops.executioner`), used by the
  CPU, CUDA and Vulkan executioners for scalar ops and scalar ops along dimensions.

The categories are ordered bool < integer < floating.

- `commonType(a, b)` is the narrowest type holding every value of both:
  - floating against non-floating: the floating type joined with the smallest
    floating type holding the other's values (HALF for 1-byte, FLOAT for 2-byte,
    DOUBLE otherwise);
  - two floating types: the wider; equally wide encodings (HALF and BFLOAT16, the
    two FLOAT8s) meet in the next wider type;
  - bool against anything: the other type;
  - same signedness: the wider;
  - mixed signedness: the signed type if it is strictly wider, else the next
    signed type (SHORT, INT, LONG), and DOUBLE for 64-bit unsigned.
- A scalar op computes in `commonType(x, z)`, widened by the scalar only when the
  scalar's category is higher (`scalarOpComputeType`). A scalar of x's category is
  weak: `floatArr.add(1e-6)` still computes in FLOAT.
- A scalar-bool op compares in x's type, widened by the scalar only when the
  scalar's category is higher (`scalarBoolOpComputeType`).

When x or the scalar has another type it is cast to the compute type. When z has
another type the kernel writes a private array (the cast x, which is already a
private copy, when there is one), and the result is assigned to z once. Arrays
the conversion creates are closed when the op completes.

### Scalar values keep their category

A scalar op built from a `Number` stores it in the type it computes in, x's type
or `commonType(x, z)` when the caller supplies z, when x is floating or x's type
holds the value exactly. A value x's type does not hold, fractional or out of
range, is stored as DOUBLE (`scalarStorageType`). A whole value that fits stays in
x's type, so `intArr.add(2.0)` computes in INT as before.

The rule depends on the value only, never on the boxed `Number` type, because it
is the one rule every route applies: `LegacyScalarOp`/`LegacyScalarBoolOp`'s tArg
path and the compiled lanes (`bindKernelExprTArgInputs`) receive the scalar as a
double tArg (the DSP plan compiler and the flat-graph compiler flatten it there).
An earlier Java rule widened a bool x only to the boxed type (`boolArr.add(2)` in
INT) and kept an out-of-range integer in x's type (`byteArr.add(300)` stored 300
as a byte, 44). The same graph then computed in INT eagerly and in DOUBLE under
DSP, and the stored byte narrowed the value. Amended 2026-11-15.

### Scalars along dimensions: one dense C-order scalar per TAD

`execScalarTad` and its bool and int variants apply `scalars[r]` to TAD `r` of x
and write TAD `r` of z, with `r` running over the TADs in C order of the
remaining dimensions. For x of shape `[2, 3, 4]` along dimension 1, TAD `r` is
position `(i, k)` with `r = i * 4 + k`. The executors check this layout with
`sd::scalar_operands::validateAlongDimension` before any kernel runs, and fail
closed when:

- z does not have x's shape;
- a dimension is outside x, repeated, or there are none;
- the scalar count is not the TAD count;
- the scalars are not dense in C order (unit extents carry no stride).

An empty x does nothing. z gets its own TAD pack, so an F-order or strided z
receives the same result as a C-order one. `ScalarKernelOperands` copies a
strided or F-order scalars operand into dense C order (a length-1 scalar is
always dense, so plain scalar ops never copy).

Vulkan has no along-dimension scalar emitter. The legacy executor instead views
the scalars at x's rank, with unit extents on the TAD dimensions and x's extents
elsewhere. That view covers the same dense elements, so the operation becomes
an ordinary broadcast of the view against x, which the binary emitters lower.

Three defects behind this rule were fixed (2026-10-15):

- The CPU loops (`scalar.hpp`, `scalar_bool.cpp`, `scalar_int.cpp`) read
  `scalars[0]` for every TAD, a regression from 13861dd5dd.
- CUDA `execScalarTad` passed x's TAD shape as x's shape, so the kernel saw a
  single TAD. It also skipped the type check and used `extraPointers[1]` as its
  stream. It now goes through the type-checked executor on the launch context's
  stream.
- The CPU `execScalarTad` and `execScalarBoolTad` described z with x's TAD pack.

### Output types do not change

The output type of every route is what it was: the caller's z, the
`Shape.pickPairwiseDataType` choice of `INDArray.add(Number)` and friends, BOOL for
scalar-bool ops, and x's type for a graph op (`calculateOutputDataTypes`).
`BaseScalarOp.calculateOutputShape` uses the type of the scalar operand only when
it is a graph input (the op's second argument). A stored scalar value never
changes the declared output type.

## Consequences

- `intArr.add(0.5)`, `mul(1.5)` and `div(2.0)` return exact DOUBLE results.
- An in-place integer op with a fractional scalar computes in a floating type and
  stores the result truncated toward zero, like a Java compound assignment:
  `[1, 2, 3, -3].muli(1.5)` is `[1, 3, 4, -4]`, where it used to multiply by 1.
  A graph op on an integer variable behaves the same way and keeps its integer
  output type.
- Comparisons keep the fraction: `[0, 1, 2].eq(0.5)` is all false, `gt(0.5)` is
  `[false, true, true]`.
- A z wider than x receives the unrounded result: a FLOAT x plus `1e-10` into a
  DOUBLE z is `(double) x + 1e-10`. A z narrower than x rounds once, after
  computing in x's type.
- LONG against a floating type, and UINT64 against a signed type, meet in DOUBLE.
  DOUBLE covers both ranges but not every 64-bit integer exactly, and no type in
  the framework does.
- Ops whose operands already share a type are unchanged: no conversion, no
  allocation.
- `ScalarOp.validateDataTypes` is unchanged. Outside experimental mode a second
  input must still have x's type; only z and scalar values may differ.
- The C++ `pickPairwiseResultType` picks the larger enum value, so it ranks
  BFLOAT16 and the FLOAT8s above DOUBLE and UINT8 above INT64. The scalar paths no
  longer use it. It still governs other pairwise output types; changing it is a
  separate decision.
- Platform tests:
  - `ScalarOpDtypeContractTest` covers:
    - the type rules, fractional scalars and in-place truncation;
    - wider and narrower outputs, and comparisons;
    - the graph op;
    - scalars along a dimension: the remaining-dimension C order of a rank-3
      x, strided and F-order scalars, F-order and view outputs, a comparison
      along a dimension, and a rejected scalar count.
  - `LegacyOpContextValidationTest`.
