# ADR 0187: Dense linear algebra rows are central carried programs

## Status

Accepted (2026-11-19; owner e2-linalg). Extends ADR-0141 (one meta emitter), ADR-0156 (RowGraph LOOP), ADR-0159
section 3p (the LINALG rows) and ADR-0184 decision 3 (a delegation lane keeps a vendor solver only as an op-list entry;
a row composes primitives). Does not change ADR-0182's NaN and tie rules for max, min and argmax: the pivot search
states its own strict comparison below.

## Context

`lu`, `cholesky`, `qr`, `solve`, `matrix_determinant`, `log_matrix_determinant`, `matrix_inverse` and `svd` were
LINEAR_SOLVE rows that stated a LINALG op (`describeLinalgContract`) and no program. Their only route was a delegation
region (LINALG/1: cuSOLVER, LAPACK through Accelerate), so every lowering lane declined them ("delegated: LINALG/1") and
the native op ran. ADR-0184 decision 3 asks that a row be a composition over primitives and that a vendor solver appear
only as an op-list entry.

Native states the arithmetic of six of the eight rows completely from the operand shapes. Only two things depend on
values: which row is the pivot, and whether a pivot (or a Cholesky radicand) is usable. Native computes in the row's own
type `T` and rounds after every operation (HALF and BFLOAT16 widen to FLOAT32 and round back), and every C/C++ build is
`-ffp-contract=off`, so no multiply-add fuses.

## Decision

### 1. One carried family, one program per matrix

`LinalgTemplates.h` is the central program of the family. It follows the TRIANGULAR_SOLVE precedent
(`CarriedStageHooks.h`): the dispatch is one invocation per independent unit (here one batch member), the lane's
`CarriedRegion` is the only vocabulary the program speaks (`index`, `add`, `mul`, `load`, `store`, `constant`,
`apply(ExprGraph)`, `loop`, `scratchLoad`, `scratchStore`, `indexOfValue`), and each invocation owns one slice of a plan
scratch slot in the factorization's work type (cholesky, determinant and log-determinant n*n; lu n*n + n; solve n*n + 3n;
qr m*n + m*k).

- `LinalgGeometry` (`linalgGeometryOf`) is read from the row's `LinalgContract`; `carried::linalgReason` names why a
  call has no central program (below).
- `LinalgGraphs` holds the 26 `ExprGraph`s the programs apply (multiply-accumulate, masked accumulate, subtract-divide,
  rounded square root, pivot candidate and choice, row counter, sign flip, scale, rank-one update, log term, ...). Every
  node is `noContraction` (`linalgUnfused`). For lu, qr, the determinants and solve every intermediate is
  `storageRound`ed, which is native's per-operation rounding in `T`. cholesky factorizes wholly in the work type with
  no step rounded and narrows once at the store, as native `cholesky_` does on CPU (`AggregateType<T>`, ADR-0154) and
  CUDA (potrf in FLOAT32).
- `linalgGraphUses` lists each graph with its input count and what it computes, so `admitFamilyStage` checks every graph
  against the lane's own table (`admitBoundGraph`) and `exprSourcesOfLinalg` states them to the conformance gate.
- `emitLinalgProgram` switches on the op; an unknown op throws.

### 2. D3, D4 and D5

- **D3, elimination and back-substitution as RowGraph LOOP.** The carried region's `loop` is the ADR-0156 LOOP token
  every carried family already lowers; the program-primitive table's POSITION entry for LINALG declares
  `LOOP`, `WIDEN`, `NARROW`, `BROADCAST` and `FILL` and requires `LANE_INDEX_BRIDGE`. No new loop kind is introduced:
  every native loop of the six rows has a trip count that is a function of (m, n, k), and the value-dependent behaviour
  (an unusable pivot column, a not-positive radicand, a zero pivot in the log-determinant) is carried as a 0/1 flag the
  next ExprGraph consumes.
- **D4, a store at a computed index.** The pivot search chooses a row number; the swap, the permutation update and the
  trailing update then store at that row. The central definition is the existing `CarriedRegion::scratchStore` /
  `scratchLoad` over `LaneComputedScratch`, addressed by an `Index`, plus one new member, `CarriedRegion::indexOfValue`:
  it NARROWs a numeric value to INT64 and calls `LaneIndexBridge::index`, so a lane with a split Value/Index
  representation converts once, in one place, and a lane with a unified one pays nothing. Row numbers travel as
  compute-type numbers (exact below 2^24 in FLOAT32 and 2^53 in DOUBLE; `linalgReason` declines larger orders).
  D4 is index-domain machinery, not an `ExprOp` / `TensorOp` primitive, so it has no vocabulary token: a lane carries it
  exactly when it implements `LaneIndexBridge` and `LaneComputedScratch`, which `carriesRegion` already requires. Its
  primitive-level evidence is a transient probe row that stores at a computed index and loads it back
  (`KernelPrimitiveTransientLaneProbeTest`), compared on every lane that carries regions; that row needs a native build
  to register, and until then the per-row parity of `LinalgLaneParityTest` is its only evidence.
- **D5, a data-dependent trip count bounded by native's cap.** None of the six rows needs it. It is the construct
  `svd` would need (decision 5), and is not introduced without a row that uses it.

### 3. The native arithmetic each program states

| Row | Native source | What the program reproduces |
|---|---|---|
| `lu` | `helpers/cpu/lup.cpp` `luNN_` 313-361, `argmaxCol` 229-251, `processColumns` 253-275, `lu_` 362-392 | column i < n-1: pivot = lowest-index row of the strictly largest `abs` in rows i..n-1 (`>` against a start of 0, so a tie keeps the lowest index and a NaN is never chosen); no candidate (all zero or NaN) means no swap and no elimination for that column (`continue`); otherwise swap the rows of the compound and the permutation vector, then for each later row `l = a(j,i) / a(i,i)` and `a(j,k) -= l * a(i,k)`, all in `T`; the permutation vector is the INT32/INT64 `linspace` with the same swaps |
| `solve` | `helpers/cpu/solve.cpp` `solveFunctor_` 75-141, `adjointMatrix_` 42-70, `generic/linalg/solve.cpp` | with `adjoint` A is transposed first (the flag is ignored inside the functor); `lu` of A; `P * b` as a dense product (a NaN or infinity in b contaminates every row, as native's gemm does); forward substitution with a unit-diagonal L, then back substitution with U, each accumulating in `AggregateType<T>` and narrowing once per store (the TRIANGULAR_SOLVE contract) |
| `matrix_determinant` | `lup.cpp` `determinant_` 399-456 | per matrix: pivot search as above; a pivot gates on `pivotValue > DataTypeUtils::min<T>()` (the smallest normal of `T`; HALF 2^-14, BFLOAT16 and FLOAT the float minimum, DOUBLE the double minimum), below it the column is left alone; the product of the diagonal in `T`, negated for an odd swap count |
| `log_matrix_determinant` | `lup.cpp` `logAbsDeterminant_` 462-498, `lup_` 144-221 | `lup_` factorization (gate and swaps as above), then the sum of `log(abs(u_kk))` in `AggregateType<T>`; the first exact-zero pivot stops the sum at `-infinity` |
| `cholesky` | `lup.cpp` `cholesky_` 702-757, `generic/linalg/cholesky.cpp` | only the lower triangle is read; row-by-row `l(c,r) = (a(c,r) - sum) / l(r,r)`, the sums in `T`, the radicand `a(c,c) - diagonalSum` must satisfy `radicand > 0` (a NaN fails it); `l(c,c) = sqrt(radicand)`; a failing radicand makes the whole lower triangle NaN and the strict upper triangle zero (`linalgFillNotPositiveDefinite`) |
| `qr` | `helpers/cpu/qr.cpp` `qrSingle` 33-105 | modified Gram-Schmidt on the columns j < min(m, n): `norm = sqrt(sum of squares)` in `T`; `norm < T(1e-10)` (HALF stores that constant as zero) makes Q column j and R row j (from column j) zero and orthogonalizes nothing; else `Q(:,j) = w(:,j) / norm`, `R(j,j) = norm`, and for each later column `R(j,k) = dot` then `w(:,k) -= dot * Q(:,j)`; reduced with m >= n and full with m <= n are the admitted call forms (`LinalgContract`) |

Batching in every row is one invocation per matrix over the leading dimensions.

### 4. Admission

The program-primitive table (`ProgramPrimitives.cpp`) declares LINALG on the POSITION presentation (the tokens above,
`LANE_INDEX_BRIDGE` required) and states the WHOLE presentation undeclared: a whole-tensor lane holds no per-invocation
carried state, so it declines with that reason and the native op supplies the call. `conditionsOfLinalg`,
`exprSourcesOfLinalg` and `exprLaneCandidatesOf` give the conformance gate the same facts the admission reads.

Lanes are classed by `LaneKind` (`LaneKind.cpp`), not by how their emitters look; the vendor solvers are helper rows,
not lanes:

| Class | Lanes | Verdict for the six rows |
|---|---|---|
| LOWERING, streamed and carrying regions (`carriesRegion`: not whole-space, index bridge available) | CPU-MLIR, Triton, NVRTC, PTX, the SPIR-V lanes (Vulkan, Level Zero), the reference streamed lane | emitted from the central program; each lane's cell is the registry's verdict. Bit-exact against the CPU artifact's native op, which runs the same serial algorithms (`lup.cpp`, `qr.cpp`, `solve.cpp`). On the CUDA artifact native is vendor-ordered (cuSOLVER `getrf` / `potrfBatched`, cuBLAS `P*b`, tree-reduced MGS norms in `qr.cu`), which no serial program rounds like: those cells are held to a centrally declared per-(engine, dtype) bound and stay UNVERIFIED until it is measured, never reported green on bit-equality |
| LOWERING, whole-space | MLX, StableHLO/TPU, the reference whole lane | declined: "a whole-tensor lane holds no per-invocation carried state"; native supplies. MLX and StableHLO are the open lowering gaps (a tensorized carried-region provider) |
| LOWERING, re-registered | Hexagon | follows CPU-MLIR (`HexagonLaneTables.cpp` re-registers its tables); a Hexagon artifact has no persistent-scratch ABI yet, so its cells are unverified until that check exists |
| DELEGATION | oneDNN Graph, OpenVINO, ARM Compute, NNAPI | no op-list entry for these rows; native supplies them by rule (ADR-0184 decision 1) |
| vendor helper rows (not lanes) | cuSOLVER, LAPACK through Accelerate | unchanged: the platform-helper rows the vendor library implements |

The registry's live `COVERAGE` verdict is the authority for a lane's cell; `LinalgLaneParityTest` holds each lane to it.

What a whole-tensor lane would need to carry the programs is a per-invocation indexed scratch with a store at a computed
index (a tensorized carried-region provider: a gather and a scatter over a chosen row, an argmax with native's strict
tie and NaN rule, and loop-carried tensors). `HasInputWrite` on those lanes (in-place input writes) is a different
capability and does not provide it.

### 5. `matrix_inverse` and `svd` have no central program

`carried::linalgReason` declines both with the reason below; the LINALG kind stays for them and for the vendor
projection, and `missingCentralProgramReason` names the carried-region family for the rest.

- `matrix_inverse` (`lup.cpp` `inverse_` 504-575): after `lup_` and the two triangular inversions it multiplies through
  `MmulHelper::mmul` (558-559), which calls the linked BLAS `sgemm` / `dgemm` for FLOAT32 and DOUBLE
  (`MmulHelper.cpp` 486-496, 563-571) and `usualGemm` for every other type. No central contraction order states that
  association, so the program cannot be bit-exact against native.
- `svd` (`helpers/cpu/svd.cpp` `SVD<T>::evalData` 1029-1100, `helpers/impl/jacobiSVD.cpp`): Jacobi sweeps up to the
  switch size, and bidiagonalization with divide and conquer above it (`svd.cpp` 739), whose secular-equation root
  search (514) and deflation are data-dependent iterations with a data-dependent output order. Stating it needs D5 plus
  the sweep, the 2x2 rotation and the sort as programs; no central program states that sequence.

## Consequences

- `lu`, `cholesky`, `qr`, `solve`, `matrix_determinant` and `log_matrix_determinant` are emitted on every streamed lane;
  a lane that cannot carry them states why in its census cell. The LINALG kind is no longer delegation-only: it keeps
  `matrix_inverse`, `svd` and the vendor projection.
- `libnd4j/KERNELSPEC_ROW_FACTS.cpu.txt` is generated, never hand-edited; it reflects the new rows when the generator
  next runs, after a native rebuild: `cd platform-tests && mvn test -Dbackend.artifactId=nd4j-native
  -Dtest=KernelPrimitiveConformanceTest#rowFactsFileIsCurrent* -Dnd4j.kernelspec.goldenUpdate=true`. Until then its LINALG
  lines (`linalg` category, `delegation:LINALG/1`) are stale, and `rowFactsFileIsCurrent` fails, as it should.
- The streamed lanes' carried-region `LOOP` token is not the RowGraph `LOOP` node of ADR-0184's building blocks: the
  outer loops of these programs are unrolled at emission (one copy per pivot ordinal), and the RowGraph node is still
  open, so LINALG stays one of ADR-0184 decision 3's named stage-hook exceptions.
- A numeric change to the native arithmetic (an accumulator type, a pivot rule, the dependence threshold) changes the
  graphs in `LinalgTemplates.h` in the same commit; `LinalgLaneParityTest` compares every lane with native bit for bit.

## Tests

`LinalgLaneParityTest` (platform-tests): every moved row on every lane the artifact loads, at FLOAT, DOUBLE, HALF and
BFLOAT16, over sixteen matrices per geometry (well conditioned, singular, near singular, a pivot at and above the
determinant gate, tied pivots, NaN as candidate / leading entry / whole column / interior entry, infinities, a
permutation, a zero matrix; Cholesky, QR tall and QR wide sets of their own), as a bare matrix, a rank-3 stack and a
rank-4 stack, at orders 1, 2 and 3 and the non-square QR shapes; results compare by bits (a NaN matches any NaN). The
streamed CPU-MLIR lane must emit each row at FLOAT and DOUBLE. `matrix_inverse` and `svd` are held to a decline with the
native result unchanged.

## Alternatives considered

- Keep the rows delegation-only: every lowering lane declines them and the program of a row lives in a vendor library
  the tests cannot compare bit for bit.
- A new LOOP kind with a data-dependent trip count (D5) for the six rows: their trip counts are fixed by the shape, so
  the construct would have no user.
- Lower `matrix_inverse` through a central GEMM contract: the contract's association differs from the linked BLAS's, so
  the result would differ from native in the last bits for FLOAT32 and DOUBLE.
