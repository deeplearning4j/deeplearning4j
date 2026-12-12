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

#ifndef LIBND4J_KERNELSPEC_LINALGREGIONMAPPING_H
#define LIBND4J_KERNELSPEC_LINALGREGIONMAPPING_H

#include <graph/kernelspec/LinalgContract.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>

// ADR-0159 Section 3p: the LINALG/1 mapping builder and its one shared decode. A cuSOLVER / rocSOLVER /
// LAPACK (Accelerate) VendorPrimitive registers linalgRegionMapping for the op it implements and reads
// every fact through decodeLinalgRegion -- never from the op name, the entry string or its own
// callInts parsing.
//
// The projected attribute vocabulary (dispatchProgramMetadata's LINALG case writes exactly these). "constraint"
// names are matched at resolution AND projected onto the call -- resolution does not forward a constraint by itself:
//   linalg_op            {LinalgOpKind}                                   (constraint)
//   compute_type         {LinalgContract::work}                           (constraint)
//   storage_type         {LinalgContract::storage}                        (constraint)
//   linalg_extents       {batch, m, n, k, nrhs, matrixStride, uCols, vCols}
//   linalg_flags         {fullMatrices, computeUV, adjoint}
//   linalg_least_squares {fast, l2} as reals (lstsq / solve_ls; {1, 0} for every other op)
//   linalg_pivot         {PivotEncoding of the native output, pivotType}
//   linalg_layout        {factorRawBuffer, vendorUplo, swapUV, normalizeRSigns, LinalgBatchPolicy}
// Operands and results are variadic (ADR-0159 G6): solve has two inputs, every other op one; svd has
// one to three outputs, lu two, the rest one. They bind in the native op's own order.
namespace sd {
namespace kernelspec {

ProgramApiMapping linalgRegionMapping(const std::string& api, const std::string& entry, int revision,
                                      DataType storage, LinalgOpKind op, ProgramRoute route = ProgramRoute::DELEGATE);

// The call's region as a LinalgContract (the same struct the native classifier and the eager wrapper
// produce), so a vendor primitive admits and runs from one type. `reason` is non-empty when the call's
// projected attributes do not state a complete region. `workspaceQuery` is a property of the vendor's
// routine family, not of the call; the primitive sets it itself.
LinalgContract decodeLinalgRegion(const ResolvedProgramCall& call);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LINALGREGIONMAPPING_H
