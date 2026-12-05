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
// Forward batchnorm's variance-plus-epsilon step, the ONE definition native batchnorm
// (helpers/cpu/batchnorm.cpp batchnorm_) and the oneDNN batchnorm primitive's native prologue
// (platform/mkldnn/onednnPrimitives.cpp OneDnnBatchNormPrimitive) both call, so the two cannot diverge.
//
// Included ONLY by those two translation units: a new header with two includers recompiles nothing else.
//
#ifndef LIBND4J_HELPERS_BATCHNORM_SCALE_H
#define LIBND4J_HELPERS_BATCHNORM_SCALE_H

#include <system/common.h>
#include <system/op_boilerplate.h>
#include <types/bfloat16.h>
#include <types/float16.h>

namespace sd {
namespace ops {
namespace helpers {

#if NOT_EXCLUDED(OP_batchnorm)
// t1 = round_T(variance + epsilon), the variance a T and epsilon the op's DOUBLE tArg. The sum is evaluated
// in DOUBLE for every T this is instantiated for: float + double is a double, and float16 / bfloat16 + double
// promote to double as well (float16.h PromotedT / ComputeT, bfloat16.h Bfloat16PromoteT / Bfloat16ComputeT).
// The double then rounds ONCE to T: double -> float directly, double -> float16 / bfloat16 through the float
// rounded to odd (float16.h / bfloat16.h double constructors). That is exactly the value native's
// `sd_sqrt<T, T>(v + epsilon)` received on its T parameter before this was factored out.
//
// No vendor primitive reproduces it: oneDNN computes nothing in double (ref_binary.cpp loads every operand,
// f64 included, as float), and round_T(v + round_T(eps)) differs from it whenever T does not represent eps
// exactly (v = 1.0f, eps = 2^-24 + 2^-50: native rounds up to 1 + 2^-23, the T-eps sum ties to 1.0f).
//
// Defined inline here rather than instantiated in batchnorm.cpp: its return type is T, which
// BUILD_SINGLE_TEMPLATE cannot express (its TEMPLATE_NAME argument carries a fixed return type,
// type_boiler_plate_expansions.h _RANDOMSINGLE).
template <typename T>
SD_INLINE T batchnormVariancePlusEpsilon(T variance, double epsilon) {
  return static_cast<T>(variance + epsilon);
}
#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_BATCHNORM_SCALE_H
