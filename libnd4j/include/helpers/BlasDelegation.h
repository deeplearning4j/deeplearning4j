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

#ifndef LIBND4J_HELPERS_BLASDELEGATION_H
#define LIBND4J_HELPERS_BLASDELEGATION_H

#include <system/common.h>

namespace sd {

// BlasHelper::delegationOff() for a translation unit that calls cuBLAS: BlasHelper.h declares its own
// cublasHandle_t/cublasStatus_t/cublasOperation_t shims in namespace sd, which collide with cublas_v2.h's types, so
// such a unit asks here instead. True while SD_BLAS_FALLBACK is set or a BlasHelper::ThreadDelegationOff is live on
// this thread (the reference harness's native baseline): every vendor GEMM is then off, host BLAS and the CUDA
// artifact's CUTLASS/cuBLAS/cuBLAS-Lt alike, and libnd4j's own kernel runs (ContractionUlpBounds.h ContractionOrder).
SD_LIB_EXPORT bool blasDelegationOff();

}  // namespace sd

#endif  // LIBND4J_HELPERS_BLASDELEGATION_H
