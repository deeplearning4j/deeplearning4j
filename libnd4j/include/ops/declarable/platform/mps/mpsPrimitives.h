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

//
// Metal Performance Shaders - composed delegation builder row tables, declared here so
// mps_blas.mm's mpsBlasOps() (the one registerDelegationBackendProvider("MPS", ...) call for
// ENGINE_MPS) can append them without mps_conv.mm exposing its primitive class directly -- the
// same split as Accelerate's acceleratePrimitives.h/accelerateOps.cpp, collapsed to row-table
// functions only since each MPS primitive class is a single-file concern.
//
// Every function here is declared unconditionally (kernelspec::DelegatedOp has no Apple SDK
// dependency) but defined only under HAVE_MPS in its own .mm file, and called only from
// mps_blas.mm's own HAVE_MPS-gated mpsBlasOps() -- so an !HAVE_MPS build never defines and never
// calls them, with no link error either way.

#ifndef SD_MPS_PRIMITIVES_H
#define SD_MPS_PRIMITIVES_H

#include <array/NDArray.h>
#include <graph/dispatch/DelegationBackend.h>

#include <vector>

namespace sd {
namespace ops {
namespace platforms {

// conv2d (forward, non-depthwise): CONV_IM2COL_GEMM windowRegionMapping rows (mps_conv.mm),
// sharing MpsConvolutionPrimitive -- the same WindowRegion -> kernelspec::ConvolutionContract
// shape AccelerateConvolutionPrimitive and cuDNN's CONVOLUTION/1 primitive already use for their
// own forward rows.
std::vector<kernelspec::DelegatedOp> mpsConvolutionRows();

// MPS has no attention row: MPSGraph attention would be the projection matmuls, the QK^T matmul, the
// scale multiply, the softmax, the PV matmul and the output-projection matmul authored as separate
// MPSGraph nodes -- several vendor operations composed for one op. That composition belongs to the
// backend's lowering, not to a delegated row.

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_MPS_PRIMITIVES_H
