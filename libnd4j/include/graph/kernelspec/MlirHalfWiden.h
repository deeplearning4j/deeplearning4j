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

#ifndef LIBND4J_KERNELSPEC_MLIRHALFWIDEN_H
#define LIBND4J_KERNELSPEC_MLIRHALFWIDEN_H

// The MLIR side of TypeLegalization::FP16_WIDEN_NARROW (ADR-0184): the f16 <-> f32 conversions of a module whose f16
// values are held as their raw 16-bit patterns (mlir/passes/BFloat16Storage.h, addHalfSoftwareLowering), on a target
// with no f16 type or f16 storage -- a Vulkan device without shaderFloat16 / storageBuffer16BitAccess, or a Level Zero
// device that reports no FP16 module flag. Implemented in impl/MlirHalfWiden.cpp beside the f16 <-> f32 subnormal
// legalization it replaces on such a target; include only inside a HAVE_MLIR block.

#include "mlir/IR/PatternMatch.h"

namespace sd {
namespace kernelspec {

// Adds to `patterns` the two arith patterns that turn every `arith.extf f16 -> f32` into the central
// composeHalfBitsToFloat and every `arith.truncf f32 -> f16` into the central composeFloatToHalfBits
// (ConversionCompositions.h, instantiated over MlirConversionLane): native float16's conversions bit for bit for every
// operand, whatever the device's float controls. This is the NarrowFloatExpansion a NarrowFloat::F16 storage pass takes.
void populateHalfBitsConversionPatterns(mlir::RewritePatternSet& patterns);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_MLIRHALFWIDEN_H
