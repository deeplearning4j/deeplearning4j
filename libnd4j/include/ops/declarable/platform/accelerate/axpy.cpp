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
// Apple Accelerate framework - AXPY implementation.
// Native contract (generic/blas/axpy.cpp): z = a * INPUT1 + INPUT0, with a from the scalar
// input 2 when present, else T_ARG(0), else 1.0. vecLib catlas_?axpby / cblas_?axpy compute it
// in place on z.
//

#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/platform_boilerplate.h>

#include "accelerateUtils.h"

#ifdef HAVE_ACCELERATE

namespace sd {
namespace ops {
namespace platforms {

PLATFORM_IMPL(axpy, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto y = INPUT_VARIABLE(1);
    auto z = OUTPUT_VARIABLE(0);

    // Same alpha source as the generic op; the CHECK admitted only a scalar input 2.
    const double alpha = block.width() > 2 ? INPUT_VARIABLE(2)->e<double>(0)
                                           : (block.getTArguments()->size() > 0 ? T_ARG(0) : 1.0);

    // The CHECK admitted C-contiguous x, y and z of one dtype and shape, so element i of each
    // buffer is the same logical element.
    const auto n = static_cast<int>(x->lengthOf());
    // z aliasing INPUT0: z = alpha * y + z. Otherwise z starts as y (unless it already is y)
    // and z = 1 * x + alpha * z.
    const bool zIsX = z->buffer() == x->buffer();
    const bool zIsY = z->buffer() == y->buffer();

    if (x->dataType() == DataType::FLOAT32) {
        const float a = static_cast<float>(alpha);
        if (zIsX) {
            cblas_saxpy(n, a, y->bufferAsT<float>(), 1, z->bufferAsT<float>(), 1);
        } else {
            if (!zIsY) cblas_scopy(n, y->bufferAsT<float>(), 1, z->bufferAsT<float>(), 1);
            catlas_saxpby(n, 1.0f, x->bufferAsT<float>(), 1, a, z->bufferAsT<float>(), 1);
        }
    } else {
        if (zIsX) {
            cblas_daxpy(n, alpha, y->bufferAsT<double>(), 1, z->bufferAsT<double>(), 1);
        } else {
            if (!zIsY) cblas_dcopy(n, y->bufferAsT<double>(), 1, z->bufferAsT<double>(), 1);
            catlas_daxpby(n, 1.0, x->bufferAsT<double>(), 1, alpha, z->bufferAsT<double>(), 1);
        }
    }

    return Status::OK;
}

PLATFORM_CHECK(axpy, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto y = INPUT_VARIABLE(1);
    auto z = OUTPUT_VARIABLE(0);

    Requirements reqs("AXPY ACCELERATE");
    // Accelerate enabled; x and z contiguous, non-empty, FLOAT32/DOUBLE, length fits in int.
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, z);

    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isContiguous(*y), EWS_MSG_INPUT1);
    reqs.expectTrue(accelerateUtils::isContiguous(*z), EWS_MSG_OUTPUT0);

    // One dtype and one shape across x, y and z (the generic op rejects anything else).
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);
    reqs.expectTrue(x->dataType() == y->dataType(), "Inputs must have same data type");
    reqs.expectTrue(z->dataType() == x->dataType(), "Output must have the input data type");
    reqs.expectTrue(x->isSameShape(y), SHAPE_MSG_INPUT1);
    reqs.expectTrue(z->isSameShape(x), "Output must have the input shape");

    // Alpha input: the generic op requires a scalar (and fails otherwise).
    if (block.width() > 2) {
        reqs.expectTrue(INPUT_VARIABLE(2)->isScalar(), "Alpha input must be a scalar");
    }

    reqs.logTheSuccess();
    return reqs;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_ACCELERATE
