/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_HELPERS_MANUAL_BATCHED_GEMM_ALPHA_H
#define LIBND4J_HELPERS_MANUAL_BATCHED_GEMM_ALPHA_H

// Where MmulHelper::manualBatchedGemm (helpers/impl/MmulHelper.cpp) applies alpha, stated once: that kernel gates its
// dense fast path on these two functions, and the kernelspec attention composition
// (kernelspec::attention_family::attentionWholeScalesQuery) reads the same functions to know which form native's
// workspace Q K^T takes.
//
//   fast path   every operand passes manualBatchedGemmFastLayout and the three storage types pass
//               manualBatchedGemmScalesLeftOperand: c[n] = 0, then over ascending k c[n] += (alpha * a[k]) * b[k][n],
//               each product and sum rounded in the storage type -- alpha is folded into every A element BEFORE its
//               product.
//   slice path  every other call (MmulHelper::mmul -> usualGemm): the plain products folded in the accumulator type,
//               then alpha * sum -- alpha scales the FINISHED chain.
//
// The two differ by a rounding whenever alpha is not a power of two (an attention scale 1 / sqrt(D)).
//
// Header-only and free of every native type but the dtype enum, so an include-closed lowering library reads it as well
// (it is listed in the Vulkan / Level Zero SD_LOWERING_FILES).

#include <array/DataType.h>
#include <system/common.h>

namespace sd {

// The dtype half of the fast-path gate: A, B and C in one storage type (the path reads B and writes C through A's
// element type) that is FLOAT32 or DOUBLE. True exactly when the fast path would fold alpha into A.
inline bool manualBatchedGemmScalesLeftOperand(DataType a, DataType b, DataType c) {
  return a == b && a == c && (a == DataType::FLOAT32 || a == DataType::DOUBLE);
}

// The layout half, for ONE operand [..., rows, cols] of rank 3 or 4: its last two axes row-major (unit column stride,
// row stride == cols) and each batch axis at least one matrix (rank 3) or one batch of matrices (rank 4) apart. Any
// other rank takes the slice path.
inline bool manualBatchedGemmFastLayout(int rank, const LongType* shape, const LongType* strides) {
  if (rank != 3 && rank != 4) return false;
  const LongType rows = shape[rank - 2];
  const LongType cols = shape[rank - 1];
  if (strides[rank - 1] != 1 || strides[rank - 2] != cols) return false;
  if (rank == 3) return strides[0] >= rows * cols;
  return strides[0] >= shape[1] * rows * cols && strides[1] >= rows * cols;
}

}  // namespace sd

#endif  // LIBND4J_HELPERS_MANUAL_BATCHED_GEMM_ALPHA_H
