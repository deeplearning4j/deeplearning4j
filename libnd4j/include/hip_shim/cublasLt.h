/* SPDX-License-Identifier: Apache-2.0 */
// Single-source HIP build shim: maps <cublasLt.h> to <hipblaslt/hipblaslt.h>.
// Placed on the include path ONLY when SD_HIP=ON.
#pragma once
#include <hip_shim/cublas_v2.h>
#include <hipblaslt/hipblaslt.h>

using cublasLtHandle_t                  = hipblasLtHandle_t;
using cublasLtMatmulDesc_t              = hipblasLtMatmulDesc_t;
using cublasLtMatrixLayout_t            = hipblasLtMatrixLayout_t;
using cublasLtMatmulPreference_t        = hipblasLtMatmulPreference_t;
using cublasLtMatmulHeuristicResult_t   = hipblasLtMatmulHeuristicResult_t;
using cublasLtMatmulAlgo_t              = hipblasLtMatmulAlgo_t;
using cublasLtOrder_t                   = hipblasLtOrder_t;

inline constexpr cublasLtOrder_t CUBLASLT_ORDER_COL = HIPBLASLT_ORDER_COL;
inline constexpr cublasLtOrder_t CUBLASLT_ORDER_ROW = HIPBLASLT_ORDER_ROW;

#define CUBLASLT_MATMUL_DESC_TRANSA                     HIPBLASLT_MATMUL_DESC_TRANSA
#define CUBLASLT_MATMUL_DESC_TRANSB                     HIPBLASLT_MATMUL_DESC_TRANSB
#define CUBLASLT_MATMUL_DESC_EPILOGUE                   HIPBLASLT_MATMUL_DESC_EPILOGUE
#define CUBLASLT_MATMUL_DESC_BIAS_POINTER               HIPBLASLT_MATMUL_DESC_BIAS_POINTER
#define CUBLASLT_MATMUL_DESC_A_SCALE_POINTER            HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER
#define CUBLASLT_MATMUL_DESC_B_SCALE_POINTER            HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER
#define CUBLASLT_MATMUL_DESC_D_SCALE_POINTER            HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER
#define CUBLASLT_EPILOGUE_DEFAULT                       HIPBLASLT_EPILOGUE_DEFAULT
#define CUBLASLT_EPILOGUE_BIAS                          HIPBLASLT_EPILOGUE_BIAS
#define CUBLASLT_MATRIX_LAYOUT_ORDER                    HIPBLASLT_MATRIX_LAYOUT_ORDER
#define CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT              HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT
#define CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET     HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET
#define CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES        HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES

#define cublasLtCreate                      hipblasLtCreate
#define cublasLtDestroy                     hipblasLtDestroy
#define cublasLtMatmulDescCreate            hipblasLtMatmulDescCreate
#define cublasLtMatmulDescDestroy           hipblasLtMatmulDescDestroy
#define cublasLtMatmulDescSetAttribute      hipblasLtMatmulDescSetAttribute
#define cublasLtMatrixLayoutCreate          hipblasLtMatrixLayoutCreate
#define cublasLtMatrixLayoutDestroy         hipblasLtMatrixLayoutDestroy
#define cublasLtMatrixLayoutSetAttribute    hipblasLtMatrixLayoutSetAttribute
#define cublasLtMatmulPreferenceCreate      hipblasLtMatmulPreferenceCreate
#define cublasLtMatmulPreferenceDestroy     hipblasLtMatmulPreferenceDestroy
#define cublasLtMatmulPreferenceSetAttribute hipblasLtMatmulPreferenceSetAttribute
#define cublasLtMatmulAlgoGetHeuristic      hipblasLtMatmulAlgoGetHeuristic
#define cublasLtMatmul                      hipblasLtMatmul
