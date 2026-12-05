/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership. Unless required by applicable
 *  law or agreed to in writing, software distributed under the License is
 *  distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 *  KIND, either express or implied. See the License for the specific language
 *  governing permissions and limitations under the License.
 *
 *  SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_MLIRSUBNORMALNARROW_H
#define LIBND4J_KERNELSPEC_MLIRSUBNORMALNARROW_H

// The one subnormal-RESULT float narrowing legalization every arith-dialect
// lane shares (MlirHalfWiden.cpp's f32 -> f16 leg, MlirFloatWiden.cpp's
// f64 -> f32 leg). A TruncF whose result lands in the narrow format's
// subnormal range (or rounds to zero) may be flushed to zero by a device whose
// float controls do not preserve the narrow width's subnormals; native's
// static_cast keeps the exact round-to-nearest-even value. The pattern computes
// that value on the operand's integer bits for every operand below the narrow
// format's smallest normal, and keeps the original TruncF result for every
// other operand. Defined in kernelspec/impl/MlirFloatWiden.cpp.
//
// Requires MLIR headers on the include path: include it only from translation
// units already compiled against MLIR.

#include <array/DataType.h>

#include "mlir/IR/PatternMatch.h"

namespace sd {
namespace kernelspec {

// Adds the TruncF legalization for the float pair `from` -> `to` (a strictly
// narrowing pair of HALF / FLOAT32 / DOUBLE; anything else throws). With
// `canonicalizeNan` the pattern also replaces a NaN operand's result with the
// narrow format's canonical quiet NaN carrying the operand's sign; without it
// the original TruncF result stands for NaN like for every non-subnormal class.
void addSubnormalResultNarrowPattern(mlir::RewritePatternSet& patterns, DataType from, DataType to,
                                     bool canonicalizeNan);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_MLIRSUBNORMALNARROW_H
