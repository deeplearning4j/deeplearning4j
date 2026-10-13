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
// Apple Accelerate framework - native copy alias via vecLib.
// BLAS primitives without a native custom-op declaration are not registered here.
//

#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/platform_boilerplate.h>

#include "accelerateUtils.h"
#include <limits>

#ifdef HAVE_ACCELERATE

namespace sd {
namespace ops {
namespace platforms {

//==============================================================================
// COPY - Vector copy: y = x
//==============================================================================

PLATFORM_IMPL(assign, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(1); // canonical assign source Y
    auto z = OUTPUT_VARIABLE(0);

    const int n = static_cast<int>(x->lengthOf());

    if (x->dataType() == DataType::FLOAT32) {
        cblas_scopy(n, x->bufferAsT<float>(), 1, z->bufferAsT<float>(), 1);
    } else if (x->dataType() == DataType::DOUBLE) {
        cblas_dcopy(n, x->bufferAsT<double>(), 1, z->bufferAsT<double>(), 1);
    }

    return Status::OK;
}

PLATFORM_CHECK(assign, ENGINE_ACCELERATE) {
    if (block.width() != 2) return false;
    const auto sdk = HelperVersionRegistry::getInstance().getHelperInfo(HelperNames::ACCELERATE);
    if (!sdk.available || !sdk.versionCompatible) return false;
    auto x = INPUT_VARIABLE(1); // canonical assign source Y
    auto z = OUTPUT_VARIABLE(0);

    if (x->isEmpty() || z->isEmpty() || !x->isSameShape(z) || x->dataType() != z->dataType() ||
        x->ordering() != z->ordering() || !isPackedLegacyShape(x->shapeInfo()) ||
        !isPackedLegacyShape(z->shapeInfo()) ||
        legacyBuffersOverlap(x->buffer(), z->buffer(), x->lengthOf() * x->sizeOfT()) ||
        x->lengthOf() > std::numeric_limits<int>::max()) return false;
    // Native assign writes broadcast(X, Y) cast to z's dtype. With Y already of z's shape and dtype
    // that is exactly Y copied bit for bit, provided X broadcasts into z's shape (otherwise native
    // replaces z with a larger broadcast result). X must share z's dtype: a string X takes native's
    // string-assign branch and an FP8 X makes native reject the mixed-dtype call.
    auto shapeSource = INPUT_VARIABLE(0);
    if (shapeSource->isEmpty() || shapeSource->dataType() != z->dataType() ||
        shapeSource->rankOf() > z->rankOf()) return false;
    for (int d = 1; d <= shapeSource->rankOf(); d++) {
        const auto dim = shapeSource->sizeAt(-d);
        if (dim != 1 && dim != z->sizeAt(-d)) return false;
    }
    Requirements reqs("COPY ACCELERATE");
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
