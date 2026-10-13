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
// Apple Accelerate framework - Transcendental functions
// Legacy transform-strict Exp/Log/Expm1/Log1p via vForce, and the binary declarable Pow.
//
// No Sqrt, Abs or Neg legacy helpers: each is one memory-bound pass (vvsqrtf, vvfabsf, vDSP_vneg) that the native
// transform already runs at memory bandwidth on more threads, so admitting them could only slow the op down
// (accelerateUtils.h, legacy helper admission).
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

//==============================================================================
// EXP - legacy transform::StrictOps::Exp
//
// vForce vvexpf/vvexp match expf/exp to vendor-ulp accuracy, but the native functor clamps its
// argument to [-88, 88] (sd_exp) where vForce overflows to +inf / underflows to 0. The vendor
// kernel runs block by block on the native thread count and the native functor recomputes, in
// the same cache-resident block, exactly the elements outside (-87, 88) and every NaN.
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(Exp, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    legacyedges::fusedUnary<simdOps::Exp>(*x, *z, vvexpf, vvexp,
                                          [](auto v) { return legacyedges::expTrusted(v); });
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Exp, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    Requirements reqs("EXP ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, z);
    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isContiguous(*z), EWS_MSG_OUTPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);
    reqs.expectEq(makeInfoVariable(z->dataType(), TYPE_MSG_OUTPUT0), x->dataType());
    reqs.expectGreaterEq(makeInfoVariable(accelerateElementsPerNativeThread(x->lengthOf(), sd::env_maxMasterThreads()),
                                          "elementsPerNativeThread"),
                         kAccelerateExpLogMinElementsPerThread);

    reqs.logTheSuccess();
    return reqs;
}

//==============================================================================
// LOG - legacy transform::StrictOps::Log
//
// vvlogf/vvlog match logf/log on normal positive finite input. The native functor maps 0 to
// log(SD_EPSILON) (p_log); zero, subnormals, negatives, +inf and NaN are recomputed natively in
// the same block (legacyedges::fusedUnary).
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(Log, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    legacyedges::fusedUnary<simdOps::Log>(*x, *z, vvlogf, vvlog,
                                          [](auto v) { return legacyedges::normalPositive(v); });
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Log, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    Requirements reqs("LOG ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, z);
    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isContiguous(*z), EWS_MSG_OUTPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);
    reqs.expectEq(makeInfoVariable(z->dataType(), TYPE_MSG_OUTPUT0), x->dataType());
    reqs.expectGreaterEq(makeInfoVariable(accelerateElementsPerNativeThread(x->lengthOf(), sd::env_maxMasterThreads()),
                                          "elementsPerNativeThread"),
                         kAccelerateExpLogMinElementsPerThread);

    reqs.logTheSuccess();
    return reqs;
}

//==============================================================================
// EXPM1 - legacy transform::StrictOps::Expm1
//
// Native: sd_expm1 = expm1f / expm1 of the argument clamped to [-88, 88], the TRUE expm1 (no cancellation near 0).
// vForce vvexpm1f / vvexpm1 are true expm1 as well (<= 1 ulp, like libm), so the two agree to <= 2 ulp relative at
// every |x|, tiny ones included -- no cancellation window to exclude. Outside the vendor's trusted range:
//   x >= 88: native clamps (expm1(88) = 1.65e38), vForce returns expm1(x) (inf in float above 88.72);
//   x <= -88: both are exactly -1 (float and double), but -inf is recomputed with the other edges;
//   subnormals (a vector library may flush them; expm1(x) == x there), +-inf and NaN.
// Those are recomputed by simdOps::Expm1 in the same cache-resident block (legacyedges::fusedUnary).
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(Expm1, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    legacyedges::fusedUnary<simdOps::Expm1>(
        *x, *z, vvexpm1f, vvexpm1,
        [](auto v) { return v < decltype(v)(88) && legacyedges::zeroOrNormalFinite(v); });
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Expm1, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    Requirements reqs("EXPM1 ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, z);
    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isContiguous(*z), EWS_MSG_OUTPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);
    reqs.expectEq(makeInfoVariable(z->dataType(), TYPE_MSG_OUTPUT0), x->dataType());
    reqs.expectGreaterEq(makeInfoVariable(accelerateElementsPerNativeThread(x->lengthOf(), sd::env_maxMasterThreads()),
                                          "elementsPerNativeThread"),
                         kAccelerateExpLogMinElementsPerThread);

    reqs.logTheSuccess();
    return reqs;
}

//==============================================================================
// LOG1P - legacy transform::StrictOps::Log1p
//
// Native: sd_log1p = log1pf / log1p (TRUE log1p, no rounding of 1 + x), with x == -1 mapped to log(SD_EPSILON).
// vForce vvlog1pf / vvlog1p are true log1p (<= 1 ulp), so the two agree to <= 2 ulp relative at every x > -1,
// tiny |x| included. x <= -1 (the epsilon edge and the NaN domain), subnormals (a vector library may flush them;
// log1p(x) == x there), +inf and NaN are recomputed by simdOps::Log1p in the same block (legacyedges::fusedUnary).
//==============================================================================

PLATFORM_TRANSFORM_STRICT_IMPL(Log1p, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    legacyedges::fusedUnary<simdOps::Log1p>(
        *x, *z, vvlog1pf, vvlog1p,
        [](auto v) { return v > decltype(v)(-1) && legacyedges::zeroOrNormalFinite(v); });
    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Log1p, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    Requirements reqs("LOG1P ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, z);
    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isContiguous(*z), EWS_MSG_OUTPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);
    reqs.expectEq(makeInfoVariable(z->dataType(), TYPE_MSG_OUTPUT0), x->dataType());
    reqs.expectGreaterEq(makeInfoVariable(accelerateElementsPerNativeThread(x->lengthOf(), sd::env_maxMasterThreads()),
                                          "elementsPerNativeThread"),
                         kAccelerateExpLogMinElementsPerThread);

    reqs.logTheSuccess();
    return reqs;
}

//==============================================================================
// POW - Power function
//==============================================================================

PLATFORM_IMPL(Pow, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto y = INPUT_VARIABLE(1);
    auto z = OUTPUT_VARIABLE(0);

    const int n = static_cast<int>(x->lengthOf());

    // Handle broadcast case - if y is scalar, use scalar power
    if (y->isScalar()) {
        if (x->dataType() == DataType::FLOAT32) {
            float exponent = y->e<float>(0);
            // For scalar exponent, we need to create a filled array
            std::vector<float> exponents(n, exponent);
            vvpowf(z->bufferAsT<float>(), exponents.data(), x->bufferAsT<float>(), &n);
        } else if (x->dataType() == DataType::DOUBLE) {
            double exponent = y->e<double>(0);
            std::vector<double> exponents(n, exponent);
            vvpow(z->bufferAsT<double>(), exponents.data(), x->bufferAsT<double>(), &n);
        }
    } else {
        // Element-wise power
        if (x->dataType() == DataType::FLOAT32) {
            vvpowf(z->bufferAsT<float>(), y->bufferAsT<float>(), x->bufferAsT<float>(), &n);
        } else if (x->dataType() == DataType::DOUBLE) {
            vvpow(z->bufferAsT<double>(), y->bufferAsT<double>(), x->bufferAsT<double>(), &n);
        }
    }

    return Status::OK;
}

PLATFORM_CHECK(Pow, ENGINE_ACCELERATE) {
    if (block.width() != 2) return false;
    auto x = INPUT_VARIABLE(0);
    auto y = INPUT_VARIABLE(1);
    auto z = OUTPUT_VARIABLE(0);

    if (x->dataType() != y->dataType() || x->dataType() != z->dataType() ||
        !x->isSameShape(z) || x->ordering() != z->ordering() ||
        (!y->isScalar() && x->ordering() != y->ordering())) return false;

    Requirements reqs("POW ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, z);
    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isContiguous(*z), EWS_MSG_OUTPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);

    // y must be either scalar or same shape as x
    reqs.expectTrue(y->isScalar() || x->isSameShape(y), SHAPE_MSG_INPUT1);

    // If not scalar, y must also be contiguous
    if (!y->isScalar()) {
        reqs.expectTrue(accelerateUtils::isContiguous(*y), EWS_MSG_INPUT1);
    }

    reqs.logTheSuccess();
    return reqs;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_ACCELERATE
