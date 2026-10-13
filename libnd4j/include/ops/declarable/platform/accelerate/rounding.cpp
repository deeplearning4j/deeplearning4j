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
// Apple Accelerate framework - Rounding functions
// The declarable rint (vvnint rounds ties to even, like rintf) and square ops.
//
// No legacy Ceiling / Floor helpers: vvceilf/vvfloorf are exact but one memory-bound
// pass that the native transform already runs at memory bandwidth on more threads, and a
// legacy helper preempts native whenever its CHECK passes (accelerateUtils.h, legacy
// helper admission).
//

#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/platform_boilerplate.h>

#include "accelerateUtils.h"

#ifdef HAVE_ACCELERATE

namespace sd {
namespace ops {
namespace platforms {

//==============================================================================
// RINT - Round to nearest integer
//==============================================================================

PLATFORM_IMPL(rint, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    const int n = static_cast<int>(x->lengthOf());

    if (x->dataType() == DataType::FLOAT32) {
        vvnintf(z->bufferAsT<float>(), x->bufferAsT<float>(), &n);
    } else if (x->dataType() == DataType::DOUBLE) {
        vvnint(z->bufferAsT<double>(), x->bufferAsT<double>(), &n);
    }

    return Status::OK;
}

PLATFORM_CHECK(rint, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    if (x->dataType() != z->dataType() || !x->isSameShape(z) || x->ordering() != z->ordering()) return false;

    Requirements reqs("RINT ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, z);
    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isContiguous(*z), EWS_MSG_OUTPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);

    reqs.logTheSuccess();
    return reqs;
}

//==============================================================================
// No round, truncate, reciprocal, rsqrt, log10, log1p or expm1 helpers.
// None of these names is a declarable op (log1p is only a DECLARE_SYN alias that
// carries Log1p's descriptor hash), so a named registration is never reached.
// Round, Reciprocal and RSqrt legacy transforms are not reproduced by vForce either:
// Round is roundf (ties away from zero, vvnint ties to even), Reciprocal/RSqrt are
// IEEE 1/x and 1/sqrt(x). The legacy Expm1 / Log1p transforms (true sd_expm1 /
// sd_log1p) DO match vForce vvexpm1f / vvlog1pf and are typed legacy helpers in
// transcendental.cpp (PLATFORM_TRANSFORM_STRICT_IMPL(Expm1 / Log1p, ...)).
//==============================================================================

//==============================================================================
// SQUARE - x^2
//==============================================================================

PLATFORM_IMPL(square, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    const vDSP_Length n = static_cast<vDSP_Length>(x->lengthOf());

    if (x->dataType() == DataType::FLOAT32) {
        // vDSP_vsq: z[i] = x[i] * x[i]
        vDSP_vsq(x->bufferAsT<float>(), 1, z->bufferAsT<float>(), 1, n);
    } else if (x->dataType() == DataType::DOUBLE) {
        vDSP_vsqD(x->bufferAsT<double>(), 1, z->bufferAsT<double>(), 1, n);
    }

    return Status::OK;
}

PLATFORM_CHECK(square, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    if (x->dataType() != z->dataType() || !x->isSameShape(z) || x->ordering() != z->ordering()) return false;

    Requirements reqs("SQUARE ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, z);
    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isContiguous(*z), EWS_MSG_OUTPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);

    reqs.logTheSuccess();
    return reqs;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_ACCELERATE
