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

#ifndef LIBND4J_KERNELSPEC_LINALGOPKIND_H
#define LIBND4J_KERNELSPEC_LINALGOPKIND_H

#include <cstdint>

// The LINALG region's op vocabulary (ADR-0159 Section 3p), on its own so KernelSpec.h can name a row's
// LINALG op without pulling in the region contract (LinalgContract.h).
namespace sd {
namespace kernelspec {

enum class LinalgOpKind : uint8_t {
  NONE = 0,
  LU,                   // lu: P A = L U, packed L\U output + 0-based permutation output
  CHOLESKY,             // cholesky: A = L L^T, lower output, strict upper zero
  QR,                   // qr: A = Q R, R with non-negative diagonal
  SVD,                  // svd: A = U diag(S) V^T, S descending
  SOLVE,                // solve: (adjoint ? A^T : A) X = B
  INVERSE,              // matrix_inverse
  DETERMINANT,          // matrix_determinant
  LOG_ABS_DETERMINANT,  // log_matrix_determinant
  LOGDET_CHOLESKY,      // logdet: the sum of log(L_ii^2) over the Cholesky factor's diagonal
  LSTSQ,                // lstsq / solve_ls: the normal equations through Cholesky (fast), else QR and one back solve
  EIG,                  // eig: general real eigendecomposition into (re, im) eigenvalues and eigenvectors
  SQRTM,                // sqrtm: principal real matrix square root via real Schur form
};

// The native op's name ("none" for NONE). Defined in impl/LinalgContract.cpp.
const char* linalgOpKindName(LinalgOpKind op);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LINALGOPKIND_H
