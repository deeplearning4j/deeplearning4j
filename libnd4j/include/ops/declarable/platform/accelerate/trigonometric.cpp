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
// Apple Accelerate framework - Trigonometric functions
// Uses vForce for sin, cos, tan, asin, acos, atan, sinh, cosh, atanh, asinh, acosh.
// These are legacy transform-strict ops (no declarable op carries these names), so
// they register by (TRANSFORM_STRICT, opNum) and are reached from NativeOpExecutioner
// via tryInvokeHelperLegacy. The native ops evaluate the same libm functions
// (platformmath.h p_*), FLOAT32/DOUBLE only, so no element needs a native fix-up.
//
// vForce is single-threaded while the native transform runs on up to
// maxMasterThreads threads, so every helper runs vForce block by block on the native
// thread count (legacyedges::fusedUnary), and the CHECK admits only arrays whose
// per-thread share is large enough for the vForce saving to beat the dispatch cost
// (kAccelerateTrigMinElementsPerThread, accelerateUtils.h).
//

#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/platform_boilerplate.h>

#include "accelerateUtils.h"
#include <ops/declarable/platform/legacy_transform_edges.h>

#ifdef HAVE_ACCELERATE

namespace sd {
namespace ops {
namespace platforms {

// vForce and libm agree on the whole domain for these functions: nothing is recomputed natively.
template <template <typename> class NativeOp>
static void vforceTrig(NDArray& x, NDArray& z, void (*vendorFloat)(float*, const float*, const int*),
                       void (*vendorDouble)(double*, const double*, const int*)) {
    legacyedges::fusedUnary<NativeOp>(x, z, vendorFloat, vendorDouble, [](auto) { return true; });
}

static bool vforceTrigUsable(const char* name, sd::graph::Context& block, NDArray* x, NDArray* z) {
    Requirements reqs(name);
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, z);
    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isContiguous(*z), EWS_MSG_OUTPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);
    reqs.expectEq(makeInfoVariable(z->dataType(), TYPE_MSG_OUTPUT0), x->dataType());
    reqs.expectGreaterEq(makeInfoVariable(accelerateElementsPerNativeThread(x->lengthOf(), sd::env_maxMasterThreads()),
                                          "elementsPerNativeThread"),
                         kAccelerateTrigMinElementsPerThread);
    reqs.logTheSuccess();
    return reqs;
}

//==============================================================================
// SIN - Sine function
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(Sin, ENGINE_ACCELERATE) {
    vforceTrig<simdOps::Sin>(*INPUT_VARIABLE(0), *OUTPUT_VARIABLE(0), vvsinf, vvsin);
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Sin, ENGINE_ACCELERATE) {
    return vforceTrigUsable("SIN ACCELERATE", block, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//==============================================================================
// COS - Cosine function
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(Cosine, ENGINE_ACCELERATE) {
    vforceTrig<simdOps::Cosine>(*INPUT_VARIABLE(0), *OUTPUT_VARIABLE(0), vvcosf, vvcos);
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Cosine, ENGINE_ACCELERATE) {
    return vforceTrigUsable("COS ACCELERATE", block, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//==============================================================================
// TAN - Tangent function
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(Tan, ENGINE_ACCELERATE) {
    vforceTrig<simdOps::Tan>(*INPUT_VARIABLE(0), *OUTPUT_VARIABLE(0), vvtanf, vvtan);
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Tan, ENGINE_ACCELERATE) {
    return vforceTrigUsable("TAN ACCELERATE", block, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//==============================================================================
// ASIN - Arc sine (inverse sine)
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(ASin, ENGINE_ACCELERATE) {
    vforceTrig<simdOps::ASin>(*INPUT_VARIABLE(0), *OUTPUT_VARIABLE(0), vvasinf, vvasin);
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(ASin, ENGINE_ACCELERATE) {
    return vforceTrigUsable("ASIN ACCELERATE", block, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//==============================================================================
// ACOS - Arc cosine (inverse cosine)
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(ACos, ENGINE_ACCELERATE) {
    vforceTrig<simdOps::ACos>(*INPUT_VARIABLE(0), *OUTPUT_VARIABLE(0), vvacosf, vvacos);
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(ACos, ENGINE_ACCELERATE) {
    return vforceTrigUsable("ACOS ACCELERATE", block, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//==============================================================================
// ATAN - Arc tangent (inverse tangent)
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(ATan, ENGINE_ACCELERATE) {
    vforceTrig<simdOps::ATan>(*INPUT_VARIABLE(0), *OUTPUT_VARIABLE(0), vvatanf, vvatan);
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(ATan, ENGINE_ACCELERATE) {
    return vforceTrigUsable("ATAN ACCELERATE", block, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//==============================================================================
// SINH - Hyperbolic sine
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(Sinh, ENGINE_ACCELERATE) {
    vforceTrig<simdOps::Sinh>(*INPUT_VARIABLE(0), *OUTPUT_VARIABLE(0), vvsinhf, vvsinh);
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Sinh, ENGINE_ACCELERATE) {
    return vforceTrigUsable("SINH ACCELERATE", block, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//==============================================================================
// COSH - Hyperbolic cosine
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(Cosh, ENGINE_ACCELERATE) {
    vforceTrig<simdOps::Cosh>(*INPUT_VARIABLE(0), *OUTPUT_VARIABLE(0), vvcoshf, vvcosh);
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Cosh, ENGINE_ACCELERATE) {
    return vforceTrigUsable("COSH ACCELERATE", block, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//==============================================================================
// ATANH - Inverse hyperbolic tangent
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(ATanh, ENGINE_ACCELERATE) {
    vforceTrig<simdOps::ATanh>(*INPUT_VARIABLE(0), *OUTPUT_VARIABLE(0), vvatanhf, vvatanh);
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(ATanh, ENGINE_ACCELERATE) {
    return vforceTrigUsable("ATANH ACCELERATE", block, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//==============================================================================
// ASINH - Inverse hyperbolic sine
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(ASinh, ENGINE_ACCELERATE) {
    vforceTrig<simdOps::ASinh>(*INPUT_VARIABLE(0), *OUTPUT_VARIABLE(0), vvasinhf, vvasinh);
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(ASinh, ENGINE_ACCELERATE) {
    return vforceTrigUsable("ASINH ACCELERATE", block, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//==============================================================================
// ACOSH - Inverse hyperbolic cosine
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(ACosh, ENGINE_ACCELERATE) {
    vforceTrig<simdOps::ACosh>(*INPUT_VARIABLE(0), *OUTPUT_VARIABLE(0), vvacoshf, vvacosh);
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(ACosh, ENGINE_ACCELERATE) {
    return vforceTrigUsable("ACOSH ACCELERATE", block, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_ACCELERATE
