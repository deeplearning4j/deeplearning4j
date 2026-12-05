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

#ifndef LIBND4J_KERNELSPEC_MATMULGEMMFLAGS_H
#define LIBND4J_KERNELSPEC_MATMULGEMMFLAGS_H

#include <graph/kernelspec/SlotDescriptor.h>

// The flags of the two-operand GEMM a MATMUL slot runs, decoded the way the
// row's MatmulContract decodes them (describeMatmulContract's GEMM expansion),
// so that every plan analysis (batched-GEMM grouping, the beta pre-zero, the
// SERIAL_FMA scope check) and every lane reads one answer for one slot.

namespace sd {
namespace kernelspec {

// generic/blas/matmul.cpp takes the integer arguments transposeA, transposeB,
// transposeZ and the arithmetic switch (nonzero selects SERIAL_FMA) and the
// float arguments alpha and beta, an omitted one at its default. A fixed GEMM
// (MatmulArgSpec::fixedGemm: vlm_vision_projection, column_parallel_linear,
// row_parallel_linear, quantized_matmul) is native mmul(A, B, C, 1, 0) and
// reads no argument whatever the call carries -- the parallel linears' tp size,
// tp rank and gather-or-reduce are not transposes, and a float is not a scale
// -- so it is untransposed, alpha 1, beta 0, legacy arithmetic.
struct MatmulGemmFlags {
  bool transposeA = false, transposeB = false, transposeZ = false;
  bool serialFma = false;
  double alpha = 1.0, beta = 0.0;
};

// Decodes `slot`'s GEMM flags into `flags`. False, with `flags` left at its
// defaults, when the slot's row is no two-operand GEMM row. A row with its own
// argument convention -- counted contraction axes (tensormmul), operand lists
// (batched_gemm), a bias (xw_plus_b, fused_attention_projection), packed
// weights, a norm prologue, an einsum equation -- carries a GEMM expansion
// without any iArg or tArg being a GEMM flag, so reading its arguments as these
// flags is a wrong decode, not a conservative one.
//
// The decode reads the row and the call's integer and float arguments only.
// The descriptor form is admission's; the live-slot form is the plan
// analyses' (batched-GEMM grouping, the beta pre-zero), which hold a plan slot.
// Both forward to the one decode over (row, iArgs, tArgs).
bool matmulGemmFlags(const KernelSpec* row, const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                     MatmulGemmFlags& flags);
bool matmulGemmFlags(const SlotDescriptor& slot, MatmulGemmFlags& flags);
// The live-slot form is in MatmulGemmFlagsSlot.h.

// The one rule every form of matmulReadsPriorOutput applies to a decoded call
// (`decoded` is matmulGemmFlags' result): it reads its output's current content
// exactly when beta != 0.
bool matmulGemmFlagsReadPriorOutput(bool decoded, const MatmulGemmFlags& flags);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_MATMULGEMMFLAGS_H
