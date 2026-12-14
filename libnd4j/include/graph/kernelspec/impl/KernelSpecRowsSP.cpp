/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch SP: the CSR / CSC / BSR / COO sparse family and the CSR graph ops
// (ops/declarable/generic/sparse/*.cpp, compat/compat_sparse_to_dense.cpp, and sparse_mul_mat in
// nn/llm_norm_moe_ops.cpp). See KernelSpecBatchRows.h.
//
// Every row here is a body-less identity row: the op's name, the arity its CUSTOM_OP_IMPL declares,
// the call arguments native reads before its body runs, the dtypes its DECLARE_TYPES admits at the
// census cell, and a sample call native accepts. A row names no program (no body, reduction,
// expansion, index movement, composite or variant) until its composite lands, so a lane's dispatch
// says "the row declares no primitive program" and native runs each call exactly as before. No row is
// an elementwise or data-movement approximation of a sparse op. The rows with a composite (RowGraph.cpp,
// "Sparse composites"): sparse_mul_mat, csr_to_dense, csr_to_dense_bp, csr_diag_mm, csr_spmm.
//
// Why each op keeps a row although it has no program yet (KernelSpecRowsQT.cpp's "Body-less rows"):
// every declarable op needs a KernelSpec row to be constructed and swept at all
// (NativeDeclarableDtypeSweepTest's NO_KERNELSPEC_ROW is a failure, never a skip).
//
// Category: FUSED_LLM, as for the body-less quantized rows. kernelCategoryTrait(FUSED_LLM) is 0, so
// the row states nothing the op-local descriptor does not. Stating the op's own MATMUL (sddmm,
// sddmm_bp) or DATA_MOVEMENT (spdiags, compat_sparse_to_dense) category without its expansion or
// index movement would make the row read as a fusable contraction or movement member. The census
// reports each such row NO_PROGRAM. sparse_mul_mat, whose program is its composite, states its
// op-local MATMUL category as moe_expert_ffn's composite row does; csr_to_dense[_bp], csr_diag_mm
// and csr_spmm keep FUSED_LLM with their composites, as the KV-cache quantize composite rows do (their
// op-local traits name no category).
//
// The programs, when they land, are compositions over registered rows, as csr_spmv's composite
// already is (RowGraph.cpp buildCsrSpmvGraph). That composite derives each nonzero's row id from
// rowPtr with unsorted_segment_sum -> cumsum -> gather, without SEARCH_SORTED, then gathers,
// multiplies and folds with unsorted_segment_sum. The same row-id derivation states csr_to_dense,
// csr_to_dense_bp, dense_to_csr_bp, csr_diag_mm, csr_spmm, csr_spmv_bp, csr_row_softmax, sddmm and
// csr_edge_aggregate SUM/MEAN, and sparse_mul_mat's native body is already gather -> broadcast
// multiply -> reduce_sum. Those composites live in RowGraph.cpp and each must reproduce native's
// fold order and accumulator type (helpers/{cpu,cuda}/sparse_*), so they are a separate unit.
// The value-sized producers (dense_to_*, coo_to_csr, csr_to_bsr, csr_add, csr_spgemm,
// csr_subgraph_extract, graph_disjoint_union's index outputs) size their outputs from operand values in the
// shape function. A composite states such an extent as the output's own (dynamic_partition's rule, KernelSpecRowsLY.cpp):
// dense_to_coo, dense_to_csr and dense_to_csc are one stable split of the scanned entries and a gather of the first
// nnz of them, nnz being the values output's extent (RowGraph.cpp buildDenseCompactionGraph). The others (coo_to_csr's
// sort and coalesce, csr_to_bsr, csr_add, csr_spgemm, csr_subgraph_extract, graph_disjoint_union) are still
// body-less. spdiags and csr_to_csc are
// NOT in that class: their extents come from shapes and I args (spdiags.cpp:74-76, csr_to_csc.cpp:99-101),
// and kSpdiagsGraph is the composite for the former.
//
// Dtypes: an op declaring ALL_FLOATS at the cell input states KDT_FLOAT_TYPES; one declaring ANY
// (bsr_spmm_bp, csr_spmm_bp, csr_spmv_bp, sddmm_bp, compat_sparse_to_dense, graph_disjoint_union[_bp])
// states KDT_COMMON_TYPES, the widest mask a body-less row states (KernelSpecRowsE.cpp). The mask is
// the sweep and sample set only: admission is the op's live DECLARE_TYPES (NativeTypePolicy.h
// effectiveKernelSpecDtypes), so no row narrows what native accepts. Every index operand is a pinned
// INT32 literal (ALL_INTS / ANY admit it), so the cell is the first value operand
// (kernelCoverageDtypeCell).
//
// Sample structures (all 4 x 4, blockDim 2), shared by the rows below:
//   A    rows {0: [1, 3], 1: [0], 2: [], 3: [2, 3]}   rowPtr {0,2,3,3,5}  colIdx {1,3,0,2,3}  nnz 5
//        (an empty row, so every op's empty-row branch runs)
//   A^T  CSC of A                                     colPtr {0,1,2,3,5}  rowIdx {1,0,3,0,3}
//   A    BSR, 2 x 2 blocks                            rowPtr {0,2,3}      colIdx {0,1,1}      nnzb 3
//   A    COO, row-major                               {(0,1),(0,3),(1,0),(3,2),(3,3)}
//   B    rows {0: [0, 1], 1: [], 2: [2], 3: [0]}      rowPtr {0,2,2,3,4}  colIdx {0,1,2,0}    nnz 4
//   A+B  per-row column union                         rowPtr {0,3,4,5,8}  colIdx {0,1,3,0,2,0,2,3}
//   A.B  Gustavson product pattern                    rowPtr {0,1,3,3,5}  colIdx {0,0,1,0,2}
// Every colIdx is sorted within its row (csr_add's and csr_spgemm's contract).

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <system/op_boilerplate.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// A as a dense [4, 4] matrix, its entries 1..5 in row-major order.
const std::vector<double> kADense = {0.0, 1.0, 0.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 5.0};
const std::vector<int64_t> kARowPtr = {0, 2, 3, 3, 5};
const std::vector<int64_t> kAColIdx = {1, 3, 0, 2, 3};
const std::vector<int64_t> kACscColPtr = {0, 1, 2, 3, 5};
const std::vector<int64_t> kACscRowIdx = {1, 0, 3, 0, 3};
const std::vector<int64_t> kABsrRowPtr = {0, 2, 3};
const std::vector<int64_t> kABsrColIdx = {0, 1, 1};
const std::vector<int64_t> kACoo = {0, 1, 0, 3, 1, 0, 3, 2, 3, 3};
const std::vector<int64_t> kBRowPtr = {0, 2, 2, 3, 4};
const std::vector<int64_t> kBColIdx = {0, 1, 2, 0};
const std::vector<int64_t> kSumRowPtr = {0, 3, 4, 5, 8};
const std::vector<int64_t> kSumColIdx = {0, 1, 3, 0, 2, 0, 2, 3};
const std::vector<int64_t> kProdRowPtr = {0, 1, 3, 3, 5};
const std::vector<int64_t> kProdColIdx = {0, 0, 1, 0, 2};

constexpr int64_t kRows = 4;
constexpr int64_t kCols = 4;
constexpr int64_t kBlockDim = 2;
constexpr int64_t kANnz = 5;
constexpr int64_t kBNnz = 4;
constexpr int64_t kSumNnz = 8;
constexpr int64_t kProdNnz = 5;
constexpr int64_t kABsrValues = 3 * kBlockDim * kBlockDim;
constexpr int64_t kFeatures = 3;

// A body-less identity row (see the header): name, category, the arity its descriptor declares and
// its sweep mask. category() resets the arity, so inputs() follows it.
KernelSpecBuilder sparseRow(const char* name, int inputs, uint32_t dtypes) {
  KernelSpecBuilder builder(name);
  builder.category(KernelCategory::FUSED_LLM)
      .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
      .dtypes(dtypes)
      .inputs(inputs);
  return builder;
}

// A pinned INT32 index operand of `values` (one-dimensional unless `shape` says otherwise).
void pin(KernelSpecBuilder& builder, int operand, const std::vector<int64_t>& values,
         std::vector<int64_t> shape = {}) {
  if (shape.empty()) shape = {static_cast<int64_t>(values.size())};
  builder.literalIntInput(operand, values, DataType::INT32, shape);
}

}  // namespace

bool registerSPRows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

  // ---- BSR ---------------------------------------------------------------------------------------------------------

#if NOT_EXCLUDED(OP_bsr_spmm)
  {
    // bsr_spmm.cpp: CUSTOM_OP_IMPL(bsr_spmm, 4, 1, false, 0, 3). (bsrValues, bsrColIdx, bsrRowPtr, B[cols, n]) ->
    // C[rows, n]; iArgs rows, cols, blockDim; values and B ALL_FLOATS, indices ALL_INTS.
    // Composite: kBsrSpmmGraph (RowGraph.cpp), block-wise matmul + scatter_add in AccT.
    extern const RowGraph kBsrSpmmGraph;
    auto row = sparseRow("bsr_spmm", 4, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols).iArgDefault("blockDim", 2, kBlockDim)
        .sampleInputShapes({{kABsrValues}, {3}, {3}, {kCols, kFeatures}})
        .composite(&kBsrSpmmGraph);
    pin(row, 1, kABsrColIdx);
    pin(row, 2, kABsrRowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_bsr_spmm_bp)
  {
    // bsr_spmm_bp.cpp: (bsrValues, bsrColIdx, bsrRowPtr, B, gradC) -> (dBsrValues, dB); iArgs rows, cols,
    // blockDim; DECLARE_TYPES ANY in (an integer gradient widens to the floating join), ALL_FLOATS out.
    // Composite: kBsrSpmmBpGraph (RowGraph.cpp), batched block GEMMs + scatter_add into AccT seed.
    extern const RowGraph kBsrSpmmBpGraph;
    auto row = sparseRow("bsr_spmm_bp", 5, KDT_COMMON_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols).iArgDefault("blockDim", 2, kBlockDim)
        .sampleInputShapes({{kABsrValues}, {3}, {3}, {kCols, kFeatures}, {kRows, kFeatures}})
        .composite(&kBsrSpmmBpGraph);
    pin(row, 1, kABsrColIdx);
    pin(row, 2, kABsrRowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_bsr_to_dense)
  {
    // bsr_to_dense.cpp: (bsrValues, bsrColIdx, bsrRowPtr) -> dense[rows, cols]; iArgs rows, cols, blockDim.
    // Composite: kBsrToDenseGraph (RowGraph.cpp), block scatter_upd over [mb*nb, bd, bd] then permute/reshape to dense.
    extern const RowGraph kBsrToDenseGraph;
    auto row = sparseRow("bsr_to_dense", 3, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols).iArgDefault("blockDim", 2, kBlockDim)
        .sampleInputShapes({{kABsrValues}, {3}, {3}})
        .composite(&kBsrToDenseGraph);
    pin(row, 1, kABsrColIdx);
    pin(row, 2, kABsrRowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_bsr_to_dense_bp)
  {
    // bsr_to_dense_bp.cpp: (bsrColIdx, bsrRowPtr, gradDense[rows, cols]) -> dBsrValues; iArgs rows, cols, blockDim;
    // REQUIREs gradDense to be [rows, cols].
    // Composite: kBsrToDenseBpGraph (RowGraph.cpp), reshape/permute gradDense into [mb*nb, bd, bd] blocks then gather.
    extern const RowGraph kBsrToDenseBpGraph;
    auto row = sparseRow("bsr_to_dense_bp", 3, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols).iArgDefault("blockDim", 2, kBlockDim)
        .sampleInputShapes({{3}, {3}, {kRows, kCols}})
        .composite(&kBsrToDenseBpGraph);
    pin(row, 0, kABsrColIdx);
    pin(row, 1, kABsrRowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif

  // ---- COO / CSC / CSR / dense conversions ---------------------------------------------------------------------------

#if NOT_EXCLUDED(OP_compat_sparse_to_dense)
  {
    // compat/compat_sparse_to_dense.cpp: CUSTOM_OP_IMPL(compat_sparse_to_dense, 3, 1, false, 0, 0). (indices[t, r],
    // shape[r], values) -> dense of `shape`'s values (setShapeValueInputs({1})); the default value (input 3) is
    // optional and not sampled. values ANY. Three in-range tuples of a [3, 3] output, one value each.
    auto row = sparseRow("compat_sparse_to_dense", 3, KDT_COMMON_TYPES);
    row.sampleInputShapes({{3, 2}, {2}, {3}});
    pin(row, 0, {0, 1, 1, 0, 2, 2}, {3, 2});
    pin(row, 1, {3, 3});
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_coo_to_csr)
  {
    // coo_to_csr.cpp: (indices[nnz, 2], values[nnz]) -> (values, colIdx, rowPtr); iArgs rows, cols. The shape
    // function coalesces duplicate pairs from the indices' values. Composite: kCooToCsrGraph (RowGraph.cpp).
    extern const RowGraph kCooToCsrGraph;
    auto row = sparseRow("coo_to_csr", 2, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols).sampleInputShapes({{kANnz, 2}, {kANnz}})
        .composite(&kCooToCsrGraph);
    pin(row, 0, kACoo, {kANnz, 2});
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_coo_to_csr_bp)
  {
    // coo_to_csr_bp.cpp: (cooIndices[nnz, 2], csrColIdx, csrRowPtr[rows + 1], gradCsrValues) -> dCooValues; iArgs
    // rows, cols. Composite: kCooToCsrBpGraph (RowGraph.cpp).
    extern const RowGraph kCooToCsrBpGraph;
    auto row = sparseRow("coo_to_csr_bp", 4, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols)
        .sampleInputShapes({{kANnz, 2}, {kANnz}, {kRows + 1}, {kANnz}})
        .composite(&kCooToCsrBpGraph);
    pin(row, 0, kACoo, {kANnz, 2});
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csc_to_dense)
  {
    // csc_to_dense.cpp: (cscValues, cscRowIdx, cscColPtr[cols + 1]) -> dense[rows, cols]; iArgs rows, cols.
    // Composite: kCscToDenseGraph (RowGraph.cpp), the nonzeros stored at cscRowIdx[k] * cols + col(k).
    extern const RowGraph kCscToDenseGraph;
    auto row = sparseRow("csc_to_dense", 3, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols)
        .sampleInputShapes({{kANnz}, {kANnz}, {kCols + 1}})
        .composite(&kCscToDenseGraph);
    pin(row, 1, kACscRowIdx);
    pin(row, 2, kACscColPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csc_to_dense_bp)
  {
    // csc_to_dense_bp.cpp: (cscRowIdx, cscColPtr, gradDense[rows, cols]) -> dCscValues; iArgs rows, cols.
    // Composite: kCscToDenseBpGraph (RowGraph.cpp), gather of gradDense at cscRowIdx[k] * cols + col(k).
    extern const RowGraph kCscToDenseBpGraph;
    auto row = sparseRow("csc_to_dense_bp", 3, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols)
        .sampleInputShapes({{kANnz}, {kCols + 1}, {kRows, kCols}})
        .composite(&kCscToDenseBpGraph);
    pin(row, 0, kACscRowIdx);
    pin(row, 1, kACscColPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_to_bsr)
  {
    // csr_to_bsr.cpp: (csrValues, csrColIdx, csrRowPtr) -> (bsrValues, bsrColIdx, bsrRowPtr); iArgs rows, cols,
    // blockDim (rows and cols divisible by it). Composite: kCsrToBsrGraph (RowGraph.cpp).
    extern const RowGraph kCsrToBsrGraph;
    auto row = sparseRow("csr_to_bsr", 3, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols).iArgDefault("blockDim", 2, kBlockDim)
        .sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}})
        .composite(&kCsrToBsrGraph);
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_to_bsr_bp)
  {
    // csr_to_bsr_bp.cpp: (csrColIdx, csrRowPtr, bsrColIdx, bsrRowPtr, gradBsrValues) -> dCsrValues; iArgs rows,
    // cols, blockDim. The BSR arrays are A's own (csr_to_bsr's outputs for the CSR above).
    // Composite: kCsrToBsrBpGraph (RowGraph.cpp).
    extern const RowGraph kCsrToBsrBpGraph;
    auto row = sparseRow("csr_to_bsr_bp", 5, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols).iArgDefault("blockDim", 2, kBlockDim)
        .sampleInputShapes({{kANnz}, {kRows + 1}, {3}, {3}, {kABsrValues}})
        .composite(&kCsrToBsrBpGraph);
    pin(row, 0, kAColIdx);
    pin(row, 1, kARowPtr);
    pin(row, 2, kABsrColIdx);
    pin(row, 3, kABsrRowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_to_csc)
  {
    // csr_to_csc.cpp: (csrValues, csrColIdx, csrRowPtr) -> (cscValues, cscRowIdx, cscColPtr); iArgs rows, cols.
    // Composite: kCsrToCscGraph (RowGraph.cpp), stable ascending (colIdx[k], k) transposePermute + scatter_upd
    // matching CPU sparse_csc.cpp and CUDA cusparseCsr2cscEx2 ALG_DEFAULT without ORDER/LOOP.
    extern const RowGraph kCsrToCscGraph;
    auto row = sparseRow("csr_to_csc", 3, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols)
        .sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}});
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    row.composite(&kCsrToCscGraph);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_to_csc_bp)
  {
    // csr_to_csc_bp.cpp: (csrColIdx, csrRowPtr, cscRowIdx, cscColPtr, gradCscValues) -> dAValues; iArgs rows, cols.
    // The CSC arrays are A's own (csr_to_csc's outputs for the CSR above).
    // Composite: kCsrToCscBpGraph (RowGraph.cpp), stable ascending (cscRowIdx[k], k) transposePermute + scatter_upd.
    extern const RowGraph kCsrToCscBpGraph;
    auto row = sparseRow("csr_to_csc_bp", 5, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols)
        .sampleInputShapes({{kANnz}, {kRows + 1}, {kANnz}, {kCols + 1}, {kANnz}})
        .composite(&kCsrToCscBpGraph);
    pin(row, 0, kAColIdx);
    pin(row, 1, kARowPtr);
    pin(row, 2, kACscRowIdx);
    pin(row, 3, kACscColPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_to_dense)
  {
    // csr_to_dense.cpp: (values, colIdx, rowPtr) -> dense[rows, cols]; iArgs rows, cols.
    // Composite: kCsrToDenseGraph (RowGraph.cpp), the nonzeros stored at row(k) * cols + colIdx[k].
    extern const RowGraph kCsrToDenseGraph;
    auto row = sparseRow("csr_to_dense", 3, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols)
        .sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}});
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    row.composite(&kCsrToDenseGraph);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_to_dense_bp)
  {
    // csr_to_dense_bp.cpp: (colIdx, rowPtr, gradDense[rows, cols]) -> dValues; iArgs rows, cols.
    // Composite: kCsrToDenseBpGraph (RowGraph.cpp), gradDense gathered at row(k) * cols + colIdx[k].
    extern const RowGraph kCsrToDenseBpGraph;
    auto row = sparseRow("csr_to_dense_bp", 3, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols)
        .sampleInputShapes({{kANnz}, {kRows + 1}, {kRows, kCols}});
    pin(row, 0, kAColIdx);
    pin(row, 1, kARowPtr);
    row.composite(&kCsrToDenseBpGraph);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_dense_to_coo)
  {
    // dense_to_coo.cpp: CUSTOM_OP_IMPL(dense_to_coo, 1, 2, false, 1, 0): dense[rows, cols] -> (indices, values);
    // tArg 0 the threshold (read unconditionally by the body), here native's documented default 0. Non-zero sample
    // values matching matrix A (nnz = 5, empty row 2) so the dynamic-size outputs are non-empty.
    // Composite: kDenseToCooGraph (RowGraph.cpp buildDenseCompactionGraph).
    extern const RowGraph kDenseToCooGraph;
    auto row = sparseRow("dense_to_coo", 1, KDT_FLOAT_TYPES);
    row.sampleInputShapes({{kRows, kCols}})
        .sampleInputValues({kADense})
        .sampleTArgs({0.0})
        .composite(&kDenseToCooGraph);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_dense_to_coo_bp)
  {
    // dense_to_coo_bp.cpp: (indices[nnz, 2], gradValues[nnz]) -> dDense[rows, cols]; iArgs rows, cols.
    // Composite: kDenseToCooBpGraph (RowGraph.cpp).
    extern const RowGraph kDenseToCooBpGraph;
    auto row = sparseRow("dense_to_coo_bp", 2, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols)
        .sampleInputShapes({{kANnz, 2}, {kANnz}})
        .composite(&kDenseToCooBpGraph);
    pin(row, 0, kACoo, {kANnz, 2});
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_dense_to_csc)
  {
    // dense_to_csc.cpp: CUSTOM_OP_IMPL(dense_to_csc, 1, 3, false, 1, 0): dense -> (cscValues, cscRowIdx,
    // cscColPtr); tArg 0 the threshold, default 0. The sample is matrix A, as dense_to_coo's.
    // Composite: kDenseToCscGraph (RowGraph.cpp buildDenseCompactionGraph).
    extern const RowGraph kDenseToCscGraph;
    auto row = sparseRow("dense_to_csc", 1, KDT_FLOAT_TYPES);
    row.sampleInputShapes({{kRows, kCols}})
        .sampleInputValues({kADense})
        .sampleTArgs({0.0})
        .composite(&kDenseToCscGraph);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_dense_to_csc_bp)
  {
    // dense_to_csc_bp.cpp: (cscRowIdx, cscColPtr[cols + 1], gradCscValues) -> dDense[rows, cols]; iArgs rows, cols.
    // Composite: kDenseToCscBpGraph (RowGraph.cpp).
    extern const RowGraph kDenseToCscBpGraph;
    auto row = sparseRow("dense_to_csc_bp", 3, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols)
        .sampleInputShapes({{kANnz}, {kCols + 1}, {kANnz}})
        .composite(&kDenseToCscBpGraph);
    pin(row, 0, kACscRowIdx);
    pin(row, 1, kACscColPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_dense_to_csr)
  {
    // dense_to_csr.cpp: CUSTOM_OP_IMPL(dense_to_csr, 1, 3, false, 1, 0): dense -> (values, colIdx, rowPtr); tArg 0
    // the threshold, default 0. The sample is matrix A, as dense_to_coo's.
    // Composite: kDenseToCsrGraph (RowGraph.cpp buildDenseCompactionGraph).
    extern const RowGraph kDenseToCsrGraph;
    auto row = sparseRow("dense_to_csr", 1, KDT_FLOAT_TYPES);
    row.sampleInputShapes({{kRows, kCols}})
        .sampleInputValues({kADense})
        .sampleTArgs({0.0})
        .composite(&kDenseToCsrGraph);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_dense_to_csr_bp)
  {
    // dense_to_csr_bp.cpp: (colIdx, rowPtr[rows + 1], gradValues) -> dDense[rows, cols]; iArgs rows, cols.
    // Composite: kDenseToCsrBpGraph (RowGraph.cpp).
    extern const RowGraph kDenseToCsrBpGraph;
    auto row = sparseRow("dense_to_csr_bp", 3, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols)
        .sampleInputShapes({{kANnz}, {kRows + 1}, {kANnz}})
        .composite(&kDenseToCsrBpGraph);
    pin(row, 0, kAColIdx);
    pin(row, 1, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif

  // ---- CSR compute ---------------------------------------------------------------------------------------------------

#if NOT_EXCLUDED(OP_csr_add)
  {
    // csr_add.cpp: CUSTOM_OP_IMPL(csr_add, 6, 3, false, 0, 2): (aValues, aColIdx, aRowPtr, bValues, bColIdx,
    // bRowPtr) -> C = A + B in CSR (per-row column union); iArgs m, n. Composite: kCsrAddGraph (RowGraph.cpp).
    extern const RowGraph kCsrAddGraph;
    auto row = sparseRow("csr_add", 6, KDT_FLOAT_TYPES);
    row.iArgDefault("m", 0, kRows).iArgDefault("n", 1, kCols)
        .sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}, {kBNnz}, {kBNnz}, {kRows + 1}})
        .composite(&kCsrAddGraph);
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    pin(row, 4, kBColIdx);
    pin(row, 5, kBRowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_add_bp)
  {
    // csr_add_bp.cpp: (aColIdx, aRowPtr, bColIdx, bRowPtr, cColIdx, cRowPtr, gradCValues) -> (dAValues, dBValues);
    // iArgs m, n. C is A + B's pattern (csr_add's outputs for the two CSRs above).
    // Composite: kCsrAddBpGraph (RowGraph.cpp).
    extern const RowGraph kCsrAddBpGraph;
    auto row = sparseRow("csr_add_bp", 7, KDT_FLOAT_TYPES);
    row.iArgDefault("m", 0, kRows).iArgDefault("n", 1, kCols)
        .sampleInputShapes(
            {{kANnz}, {kRows + 1}, {kBNnz}, {kRows + 1}, {kSumNnz}, {kRows + 1}, {kSumNnz}})
        .composite(&kCsrAddBpGraph);
    pin(row, 0, kAColIdx);
    pin(row, 1, kARowPtr);
    pin(row, 2, kBColIdx);
    pin(row, 3, kBRowPtr);
    pin(row, 4, kSumColIdx);
    pin(row, 5, kSumRowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_diag_mm)
  {
    // csr_diag_mm.cpp: (aValues, aColIdx, aRowPtr, dl[rows], dr[cols]) -> dl[i] * A[i, j] * dr[j] at A's pattern;
    // iArgs rows, cols.
    // Composite: kCsrDiagMmGraph (RowGraph.cpp), (dl[row(k)] * aValues[k]) * dr[colIdx[k]] in native's value join.
    extern const RowGraph kCsrDiagMmGraph;
    auto row = sparseRow("csr_diag_mm", 5, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols)
        .sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}, {kRows}, {kCols}});
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    row.composite(&kCsrDiagMmGraph);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_diag_mm_bp)
  {
    // csr_diag_mm_bp.cpp: (aValues, aColIdx, aRowPtr, dl, dr, gradOut[nnz]) -> (dAValues, ddl, ddr); iArgs rows,
    // cols. Composite: kCsrDiagMmBpGraph (RowGraph.cpp).
    extern const RowGraph kCsrDiagMmBpGraph;
    auto row = sparseRow("csr_diag_mm_bp", 6, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols)
        .sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}, {kRows}, {kCols}, {kANnz}})
        .composite(&kCsrDiagMmBpGraph);
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_sddmm_sparse)
  {
    // csr_sddmm_sparse.cpp: CUSTOM_OP_IMPL(csr_sddmm_sparse, 8, 1, false, 0, 3): (targetRowPtr, targetColIdx,
    // Lvalues, LcolIdx, LrowPtr, Mvalues, McolIdx, MrowPtr) -> (L . M^T) sampled at the target; iArgs P, Q, R. The
    // target, L and M all take A's pattern (P = Q = R = 4).
    // Composite: kCsrSddmmSparseGraph (RowGraph.cpp), bounded dense AccT materialization + SDDMM.
    extern const RowGraph kCsrSddmmSparseGraph;
    auto row = sparseRow("csr_sddmm_sparse", 8, KDT_FLOAT_TYPES);
    row.iArgDefault("P", 0, kRows).iArgDefault("Q", 1, kRows).iArgDefault("R", 2, kCols)
        .sampleInputShapes(
            {{kRows + 1}, {kANnz}, {kANnz}, {kANnz}, {kRows + 1}, {kANnz}, {kANnz}, {kRows + 1}})
        .composite(&kCsrSddmmSparseGraph);
    pin(row, 0, kARowPtr);
    pin(row, 1, kAColIdx);
    pin(row, 3, kAColIdx);
    pin(row, 4, kARowPtr);
    pin(row, 6, kAColIdx);
    pin(row, 7, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_sddmm_sparse_bp)
  {
    // csr_sddmm_sparse_bp.cpp: CUSTOM_OP_IMPL(csr_sddmm_sparse_bp, 9, 2, false, 0, 3): (targetRowPtr, targetColIdx,
    // LcolIdx, LrowPtr, McolIdx, MrowPtr, Lvalues, Mvalues, gradOut[tnnz]) -> (dLvalues, dMvalues); iArgs P, Q, R.
    // Composite: kCsrSddmmSparseBpGraph (RowGraph.cpp), bounded dense AccT scatter_add + CSR gather.
    extern const RowGraph kCsrSddmmSparseBpGraph;
    auto row = sparseRow("csr_sddmm_sparse_bp", 9, KDT_FLOAT_TYPES);
    row.iArgDefault("P", 0, kRows).iArgDefault("Q", 1, kRows).iArgDefault("R", 2, kCols)
        .sampleInputShapes({{kRows + 1}, {kANnz}, {kANnz}, {kRows + 1}, {kANnz}, {kRows + 1}, {kANnz}, {kANnz},
                            {kANnz}})
        .composite(&kCsrSddmmSparseBpGraph);
    pin(row, 0, kARowPtr);
    pin(row, 1, kAColIdx);
    pin(row, 2, kAColIdx);
    pin(row, 3, kARowPtr);
    pin(row, 4, kAColIdx);
    pin(row, 5, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_spgemm)
  {
    // csr_spgemm.cpp: (aValues, aColIdx, aRowPtr[m + 1], bValues, bColIdx, bRowPtr[k + 1]) -> C = A . B in CSR;
    // iArgs m, k, n. Composite: kCsrSpgemmGraph (RowGraph.cpp).
    extern const RowGraph kCsrSpgemmGraph;
    auto row = sparseRow("csr_spgemm", 6, KDT_FLOAT_TYPES);
    row.iArgDefault("m", 0, kRows).iArgDefault("k", 1, kCols).iArgDefault("n", 2, kCols)
        .sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}, {kBNnz}, {kBNnz}, {kCols + 1}})
        .composite(&kCsrSpgemmGraph);
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    pin(row, 4, kBColIdx);
    pin(row, 5, kBRowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_spgemm_bp)
  {
    // csr_spgemm_bp.cpp: CUSTOM_OP_IMPL(csr_spgemm_bp, 9, 2, false, 0, 3): (aValues, aColIdx, aRowPtr, bValues,
    // bColIdx, bRowPtr, cColIdx, cRowPtr, gradCValues) -> (dAValues, dBValues); iArgs m, k, n. C is A . B's pattern.
    // Composite: kCsrSpgemmBpGraph (RowGraph.cpp).
    extern const RowGraph kCsrSpgemmBpGraph;
    auto row = sparseRow("csr_spgemm_bp", 9, KDT_FLOAT_TYPES);
    row.iArgDefault("m", 0, kRows).iArgDefault("k", 1, kCols).iArgDefault("n", 2, kCols)
        .sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}, {kBNnz}, {kBNnz}, {kCols + 1}, {kProdNnz}, {kRows + 1},
                            {kProdNnz}})
        .composite(&kCsrSpgemmBpGraph);
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    pin(row, 4, kBColIdx);
    pin(row, 5, kBRowPtr);
    pin(row, 6, kProdColIdx);
    pin(row, 7, kProdRowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_spmm)
  {
    // csr_spmm.cpp: (values, colIdx, rowPtr, B) -> op(A) . B; iArgs rows, cols, transposeA (any nonzero transposes;
    // B has cols rows, rows when transposed). The sample is the untransposed call.
    // Composite: kCsrSpmmGraph (A . B), the alternative kCsrSpmmTransposeGraph (A^T . B, any nonzero transposeA), each
    // chosen by its extent rule (RowGraph.cpp, as csr_spmv's pair).
    extern const RowGraph kCsrSpmmGraph;
    extern const RowGraph kCsrSpmmTransposeGraph;
    auto row = sparseRow("csr_spmm", 4, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols).iArgDefault("transposeA", 2, 0)
        .sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}, {kCols, kFeatures}});
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    row.composite(&kCsrSpmmGraph).compositeAlternatives({&kCsrSpmmTransposeGraph});
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_spmm_bp)
  {
    // csr_spmm_bp.cpp: (values, colIdx, rowPtr, B, gradC) -> (dAValues, dB); iArgs rows, cols, transposeA;
    // DECLARE_TYPES ANY in, ALL_FLOATS out.
    // Composite: kCsrSpmmBpGraph (transposeA == 0), alternative kCsrSpmmBpTransposeGraph (nonzero transposeA).
    extern const RowGraph kCsrSpmmBpGraph;
    extern const RowGraph kCsrSpmmBpTransposeGraph;
    auto row = sparseRow("csr_spmm_bp", 5, KDT_COMMON_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols).iArgDefault("transposeA", 2, 0)
        .sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}, {kCols, kFeatures}, {kRows, kFeatures}})
        .composite(&kCsrSpmmBpGraph)
        .compositeAlternatives({&kCsrSpmmBpTransposeGraph});
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_spmm_semiring)
  {
    // csr_spmm_semiring.cpp: (values, colIdx, rowPtr, B[cols, n]) -> A (x) B; iArgs rows, cols, semiring (0
    // PLUS_TIMES .. 4 MIN_TIMES), here PLUS_TIMES.
    // Composite: kCsrSpmmSemiringGraph (RowGraph.cpp, semiring == 0), and one alternative per semiring 1..4
    // (buildCsrSemiringGraph), each at the row's own A with its semiring code.
    extern const RowGraph kCsrSpmmSemiringGraph;
    extern const RowGraph kCsrSpmmSemiringMinPlusGraph;
    extern const RowGraph kCsrSpmmSemiringMaxPlusGraph;
    extern const RowGraph kCsrSpmmSemiringOrAndGraph;
    extern const RowGraph kCsrSpmmSemiringMinTimesGraph;
    auto row = sparseRow("csr_spmm_semiring", 4, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols).iArgDefault("semiring", 2, 0)
        .sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}, {kCols, kFeatures}})
        .composite(&kCsrSpmmSemiringGraph)
        .compositeAlternatives({&kCsrSpmmSemiringMinPlusGraph, &kCsrSpmmSemiringMaxPlusGraph,
                                &kCsrSpmmSemiringOrAndGraph, &kCsrSpmmSemiringMinTimesGraph});
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_spmv_bp)
  {
    // csr_spmv_bp.cpp: (values, colIdx, rowPtr, x, gradY) -> (dAValues, dx); iArgs rows, cols, transposeA;
    // DECLARE_TYPES ANY in, ALL_FLOATS out. The sample is the untransposed call (x [cols], gradY [rows]).
    extern const RowGraph kCsrSpmvBpGraph;
    extern const RowGraph kCsrSpmvBpTransposeGraph;
    auto row = sparseRow("csr_spmv_bp", 5, KDT_COMMON_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols).iArgDefault("transposeA", 2, 0)
        .sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}, {kCols}, {kRows}})
        .composite(&kCsrSpmvBpGraph)
        .compositeAlternatives({&kCsrSpmvBpTransposeGraph});
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_spmv_semiring)
  {
    // csr_spmv_semiring.cpp: (values, colIdx, rowPtr, x[cols]) -> y[rows]; iArgs rows, cols, semiring, here
    // PLUS_TIMES.
    // Composite: kCsrSpmvSemiringGraph (RowGraph.cpp, semiring == 0), and one alternative per semiring 1..4
    // (buildCsrSemiringGraph), each at the row's own A with its semiring code.
    extern const RowGraph kCsrSpmvSemiringGraph;
    extern const RowGraph kCsrSpmvSemiringMinPlusGraph;
    extern const RowGraph kCsrSpmvSemiringMaxPlusGraph;
    extern const RowGraph kCsrSpmvSemiringOrAndGraph;
    extern const RowGraph kCsrSpmvSemiringMinTimesGraph;
    auto row = sparseRow("csr_spmv_semiring", 4, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols).iArgDefault("semiring", 2, 0)
        .sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}, {kCols}})
        .composite(&kCsrSpmvSemiringGraph)
        .compositeAlternatives({&kCsrSpmvSemiringMinPlusGraph, &kCsrSpmvSemiringMaxPlusGraph,
                                &kCsrSpmvSemiringOrAndGraph, &kCsrSpmvSemiringMinTimesGraph});
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_sddmm)
  {
    // sddmm.cpp: (rowPtr, colIdx, D1[rows, p], D2[cols, p]) -> (D1 . D2^T) at the pattern; iArgs rows, cols.
    extern const RowGraph kSddmmGraph;
    auto row = sparseRow("sddmm", 4, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols)
        .sampleInputShapes({{kRows + 1}, {kANnz}, {kRows, kFeatures}, {kCols, kFeatures}})
        .composite(&kSddmmGraph);
    pin(row, 0, kARowPtr);
    pin(row, 1, kAColIdx);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_sddmm_bp)
  {
    // sddmm_bp.cpp: (rowPtr, colIdx, D1, D2, gradOut[nnz]) -> (dD1, dD2); iArgs rows, cols; DECLARE_TYPES ANY in,
    // ALL_FLOATS out. The fold runs in the accumulator (the native AccT rule), scatter-added into the dense outputs.
    extern const RowGraph kSddmmBpGraph;
    auto row = sparseRow("sddmm_bp", 5, KDT_COMMON_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("cols", 1, kCols)
        .sampleInputShapes({{kRows + 1}, {kANnz}, {kRows, kFeatures}, {kCols, kFeatures}, {kANnz}})
        .composite(&kSddmmBpGraph);
    pin(row, 0, kARowPtr);
    pin(row, 1, kAColIdx);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_spdiags)
  {
    // spdiags.cpp: CUSTOM_OP_IMPL(spdiags, 1, 3, false, 0, 1): diag[n] -> the n x n diagonal CSR; iArg n (at most
    // diag's length).
    extern const RowGraph kSpdiagsGraph;
    auto row = sparseRow("spdiags", 1, KDT_FLOAT_TYPES).composite(&kSpdiagsGraph);
    row.iArgDefault("n", 0, kRows).sampleInputShapes({{kRows}});
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_sparse_mul_mat)
  {
    // nn/llm_norm_moe_ops.cpp: CUSTOM_OP_IMPL(sparse_mul_mat, 3, 1, false, 0, 0): (input[T, H], sparseWeights[E, H,
    // D], indices[T]) -> out[t, d] = sum_h input[t, h] * sparseWeights[indices[t], h, d]. Two experts, both used.
    // Composite: kSparseMulMatGraph (RowGraph.cpp), native's gather -> broadcast multiply -> reduce_sum. Its op-local
    // trait is MATMUL, so the row states that category (moe_expert_ffn's composite row); category() resets the arity.
    extern const RowGraph kSparseMulMatGraph;
    KernelSpecBuilder row("sparse_mul_mat");
    row.category(KernelCategory::MATMUL)
        .traits(kernelCategoryTrait(KernelCategory::MATMUL))
        .dtypes(KDT_FLOAT_TYPES)
        .inputs(3)
        .sampleInputShapes({{4, kFeatures}, {2, kFeatures, 5}, {4}});
    pin(row, 2, {0, 1, 1, 0});
    row.composite(&kSparseMulMatGraph);
    require(row.registerSpec(&rowErr));
  }
#endif

  // ---- CSR graph ops -------------------------------------------------------------------------------------------------

#if NOT_EXCLUDED(OP_csr_edge_aggregate)
  {
    // csr_edge_aggregate.cpp: (rowPtr[rows + 1], edgeMsg[nnz, F]) -> out[rows, F]; iArgs rows, mode (0 SUM, 1
    // MEAN, 2 MAX), here SUM. Row 2 is empty, so its 0 fill runs.
    extern const RowGraph kCsrEdgeAggregateSumGraph;
    extern const RowGraph kCsrEdgeAggregateMeanGraph;
    extern const RowGraph kCsrEdgeAggregateMaxGraph;
    auto row = sparseRow("csr_edge_aggregate", 2, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("mode", 1, 0).sampleInputShapes({{kRows + 1}, {kANnz, kFeatures}})
        .composite(&kCsrEdgeAggregateSumGraph)
        .compositeAlternatives({&kCsrEdgeAggregateMeanGraph, &kCsrEdgeAggregateMaxGraph});
    pin(row, 0, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_edge_aggregate_bp)
  {
    // csr_edge_aggregate_bp.cpp: (rowPtr, edgeMsg[nnz, F], gradOut[rows, F]) -> dEdgeMsg; iArgs rows, mode.
    extern const RowGraph kCsrEdgeAggregateBpSumGraph;
    extern const RowGraph kCsrEdgeAggregateBpMeanGraph;
    extern const RowGraph kCsrEdgeAggregateBpMaxGraph;
    auto row = sparseRow("csr_edge_aggregate_bp", 3, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).iArgDefault("mode", 1, 0)
        .sampleInputShapes({{kRows + 1}, {kANnz, kFeatures}, {kRows, kFeatures}})
        .composite(&kCsrEdgeAggregateBpSumGraph)
        .compositeAlternatives({&kCsrEdgeAggregateBpMeanGraph, &kCsrEdgeAggregateBpMaxGraph});
    pin(row, 0, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_edge_gather_bp)
  {
    // csr_edge_gather_bp.cpp: CUSTOM_OP_IMPL(csr_edge_gather_bp, 3, 1, false, 0, 0): (colIdx[nnz], X[n, F] (shape
    // only), gradEdge[nnz, F]) -> dX[n, F], a scatter-add that drops an out-of-range id (ADR 0128). The ids are
    // csr_edge_gather's own sample, so id 3 is out of range of X's 3 rows and the dropped-gradient branch runs.
    // Composite: kCsrEdgeGatherBpGraph (RowGraph.cpp), zeros_as(X) cast to accumulator + scatter_add(lock=false,
    // checkIndices=false).
    extern const RowGraph kCsrEdgeGatherBpGraph;
    auto row = sparseRow("csr_edge_gather_bp", 3, KDT_FLOAT_TYPES);
    row.sampleInputShapes({{4}, {3, 2}, {4, 2}}).composite(&kCsrEdgeGatherBpGraph);
    pin(row, 0, {2, 0, 3, 1});
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_row_softmax)
  {
    // csr_row_softmax.cpp: (values[nnz], rowPtr[rows + 1]) -> per-row softmax over the row's nonzeros; iArg rows.
    extern const RowGraph kCsrRowSoftmaxGraph;
    auto row = sparseRow("csr_row_softmax", 2, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).sampleInputShapes({{kANnz}, {kRows + 1}}).composite(&kCsrRowSoftmaxGraph);
    pin(row, 1, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_row_softmax_bp)
  {
    // csr_row_softmax_bp.cpp: (alpha[nnz], rowPtr, gradOut[nnz]) -> dValues; iArg rows. The backward is the plain
    // gradient identity (the row's dot in the accumulator, alpha * (gradOut - dot), cast once), so it lowers even
    // though the forward stays body-less (its bounded row softmax has no exact row primitive).
    extern const RowGraph kCsrRowSoftmaxBpGraph;
    auto row = sparseRow("csr_row_softmax_bp", 3, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).sampleInputShapes({{kANnz}, {kRows + 1}, {kANnz}}).composite(&kCsrRowSoftmaxBpGraph);
    pin(row, 1, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_segment_max)
  {
    // csr_segment_max.cpp: (colIdx, rowPtr, X[n, f]) -> out[i, :] = max over row i's neighbours' X rows (empty row
    // 0); iArg rows. A's column ids name X's 4 rows.
    auto row = sparseRow("csr_segment_max", 3, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows).sampleInputShapes({{kANnz}, {kRows + 1}, {kCols, kFeatures}});
    pin(row, 0, kAColIdx);
    pin(row, 1, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_segment_max_bp)
  {
    // csr_segment_max_bp.cpp: (colIdx, rowPtr, X[n, f], gradOut[rows, f]) -> dX; iArg rows.
    auto row = sparseRow("csr_segment_max_bp", 4, KDT_FLOAT_TYPES);
    row.iArgDefault("rows", 0, kRows)
        .sampleInputShapes({{kANnz}, {kRows + 1}, {kCols, kFeatures}, {kRows, kFeatures}});
    pin(row, 0, kAColIdx);
    pin(row, 1, kARowPtr);
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_subgraph_extract)
  {
    // csr_subgraph_extract.cpp: (values, colIdx, rowPtr[N + 1], nodeIdx[K] sorted) -> the induced subgraph's CSR;
    // iArgs N, K. Nodes {0, 3} keep edges (0, 3) and (3, 3) and drop the rest. Composite: kCsrSubgraphExtractGraph.
    extern const RowGraph kCsrSubgraphExtractGraph;
    auto row = sparseRow("csr_subgraph_extract", 4, KDT_FLOAT_TYPES);
    row.iArgDefault("N", 0, kRows).iArgDefault("K", 1, 2).sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}, {2}})
        .composite(&kCsrSubgraphExtractGraph);
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    pin(row, 3, {0, 3});
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_csr_subgraph_extract_bp)
  {
    // csr_subgraph_extract_bp.cpp: (values, colIdx, rowPtr, nodeIdx, dNewValues[nnz']) -> dValues; iArgs N, K. The
    // forward sample keeps two edges. Composite: kCsrSubgraphExtractBpGraph.
    extern const RowGraph kCsrSubgraphExtractBpGraph;
    auto row = sparseRow("csr_subgraph_extract_bp", 5, KDT_FLOAT_TYPES);
    row.iArgDefault("N", 0, kRows).iArgDefault("K", 1, 2)
        .sampleInputShapes({{kANnz}, {kANnz}, {kRows + 1}, {2}, {2}})
        .composite(&kCsrSubgraphExtractBpGraph);
    pin(row, 1, kAColIdx);
    pin(row, 2, kARowPtr);
    pin(row, 3, {0, 3});
    require(row.registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_graph_disjoint_union)
  {
    // graph_disjoint_union.cpp: CUSTOM_OP_IMPL(graph_disjoint_union, -2, 5, false, 0, 1): 4K inputs (X_k, vals_k,
    // colIdx_k, rowPtr_k) -> (X, vals, colIdx, rowPtr, batchVec); iArg K. DECLARE_TYPES ANY. The sample is one graph
    // (K = 1), the minimum arity.
    auto row = sparseRow("graph_disjoint_union", 4, KDT_COMMON_TYPES);
    row.iArgDefault("K", 0, 1).sampleInputShapes({{kRows, kFeatures}, {kANnz}, {kANnz}, {kRows + 1}});
    pin(row, 2, kAColIdx);
    pin(row, 3, kARowPtr);
    require(row.registerSpec(&rowErr));

    // graph_disjoint_union_bp, registered by the forward's translation unit (its guard): CUSTOM_OP_IMPL(
    // graph_disjoint_union_bp, -2, -2, false, 0, 1): the forward's 4K inputs then dX_combined and dVals_combined ->
    // K dX_k then K dVals_k; iArg K. DECLARE_TYPES ANY.
    // Composite: kGraphDisjointUnionBpGraph (RowGraph.cpp), K = 1 fixed arity; variadic K > 1 routes to native.
    extern const RowGraph kGraphDisjointUnionBpGraph;
    extern const RowGraph kGraphDisjointUnionBpK2Graph;
    extern const RowGraph kGraphDisjointUnionBpK3Graph;
    auto bp = sparseRow("graph_disjoint_union_bp", 6, KDT_COMMON_TYPES);
    bp.iArgDefault("K", 0, 1)
        .sampleInputShapes({{kRows, kFeatures}, {kANnz}, {kANnz}, {kRows + 1}, {kRows, kFeatures}, {kANnz}})
        .composite(&kGraphDisjointUnionBpGraph)
        .compositeAlternatives({&kGraphDisjointUnionBpK2Graph, &kGraphDisjointUnionBpK3Graph});
    pin(bp, 2, kAColIdx);
    pin(bp, 3, kARowPtr);
    require(bp.registerSpec(&rowErr));
  }
#endif

  return ok;
}

}  // namespace kernelspec
}  // namespace sd
