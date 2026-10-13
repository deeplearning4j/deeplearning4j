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
// Apple Accelerate framework - Comparison and element-wise min/max operations
// Uses vDSP for optimized maximum, minimum and clip operations
//
// No legacy Sign helper: the former one was a scalar C++ loop (no vendor kernel) running
// single-threaded against the multi-threaded native transform of the same loop.
//

#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/platform_boilerplate.h>

#include "accelerateUtils.h"

#include <cmath>
#include <limits>

#ifdef HAVE_ACCELERATE

namespace sd {
namespace ops {
namespace platforms {

//==============================================================================
// MAXIMUM - Element-wise maximum of two arrays
//==============================================================================

PLATFORM_IMPL(maximum, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto y = INPUT_VARIABLE(1);
    auto z = OUTPUT_VARIABLE(0);

    const vDSP_Length n = static_cast<vDSP_Length>(x->lengthOf());

    if (x->dataType() == DataType::FLOAT32) {
        vDSP_vmax(x->bufferAsT<float>(), 1,
                  y->bufferAsT<float>(), 1,
                  z->bufferAsT<float>(), 1, n);
    } else if (x->dataType() == DataType::DOUBLE) {
        vDSP_vmaxD(x->bufferAsT<double>(), 1,
                   y->bufferAsT<double>(), 1,
                   z->bufferAsT<double>(), 1, n);
    }

    return Status::OK;
}

PLATFORM_CHECK(maximum, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto y = INPUT_VARIABLE(1);
    auto z = OUTPUT_VARIABLE(0);

    Requirements reqs("MAXIMUM ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, z);
    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isContiguous(*y), EWS_MSG_INPUT1);
    reqs.expectTrue(accelerateUtils::isContiguous(*z), EWS_MSG_OUTPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);
    reqs.expectTrue(x->isSameShape(y), SHAPE_MSG_INPUT1);

    reqs.logTheSuccess();
    return reqs;
}

//==============================================================================
// MINIMUM - Element-wise minimum of two arrays
//==============================================================================

PLATFORM_IMPL(minimum, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto y = INPUT_VARIABLE(1);
    auto z = OUTPUT_VARIABLE(0);

    const vDSP_Length n = static_cast<vDSP_Length>(x->lengthOf());

    if (x->dataType() == DataType::FLOAT32) {
        vDSP_vmin(x->bufferAsT<float>(), 1,
                  y->bufferAsT<float>(), 1,
                  z->bufferAsT<float>(), 1, n);
    } else if (x->dataType() == DataType::DOUBLE) {
        vDSP_vminD(x->bufferAsT<double>(), 1,
                   y->bufferAsT<double>(), 1,
                   z->bufferAsT<double>(), 1, n);
    }

    return Status::OK;
}

PLATFORM_CHECK(minimum, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto y = INPUT_VARIABLE(1);
    auto z = OUTPUT_VARIABLE(0);

    Requirements reqs("MINIMUM ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, z);
    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isContiguous(*y), EWS_MSG_INPUT1);
    reqs.expectTrue(accelerateUtils::isContiguous(*z), EWS_MSG_OUTPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);
    reqs.expectTrue(x->isSameShape(y), SHAPE_MSG_INPUT1);

    reqs.logTheSuccess();
    return reqs;
}

//==============================================================================
// CLIP_BY_VALUE - Clip values to a range [min, max]
//==============================================================================

PLATFORM_IMPL(clipbyvalue, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    // Preserve native DOUBLE bounds; narrow only for the FLOAT32 vDSP call.
    const double minValD = T_ARG(0);
    const double maxValD = T_ARG(1);
    float minVal = static_cast<float>(minValD);
    float maxVal = static_cast<float>(maxValD);

    const vDSP_Length n = static_cast<vDSP_Length>(x->lengthOf());

    if (x->dataType() == DataType::FLOAT32) {
        vDSP_vclip(x->bufferAsT<float>(), 1,
                   &minVal, &maxVal,
                   z->bufferAsT<float>(), 1, n);
    } else if (x->dataType() == DataType::DOUBLE) {
        vDSP_vclipD(x->bufferAsT<double>(), 1,
                    &minValD, &maxValD,
                    z->bufferAsT<double>(), 1, n);
    }

    return Status::OK;
}

PLATFORM_CHECK(clipbyvalue, ENGINE_ACCELERATE) {
    if (block.width() != 1 || block.numT() < 2) return false;
    if (!(T_ARG(0) < T_ARG(1))) return false;
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    if (x->dataType() != z->dataType() || !x->isSameShape(z) || x->ordering() != z->ordering()) return false;

    // helpers/cpu/clip.cpp's clipByValue_<T> compares the array element (promoted to double, the
    // bound's type) against the exact double bound; for a FLOAT32 array, vDSP_vclip instead compares
    // at float precision against the bound narrowed to float. The two can disagree for x values
    // strictly between the float-rounded bound and the true double bound, so a FLOAT32 array requires
    // both bounds to be exactly representable in float32 (no rounding on narrowing). DOUBLE arrays
    // compare at the same double precision natively and via vDSP_vclipD, so no narrowing occurs there.
    if (x->dataType() == DataType::FLOAT32) {
        const double minValD = T_ARG(0);
        const double maxValD = T_ARG(1);
        if (static_cast<double>(static_cast<float>(minValD)) != minValD) return false;
        if (static_cast<double>(static_cast<float>(maxValD)) != maxValD) return false;
    }

    Requirements reqs("CLIP_BY_VALUE ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, z);
    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isContiguous(*z), EWS_MSG_OUTPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);
    reqs.expectTrue(block.getTArguments()->size() >= 2, "Need min and max T arguments");

    reqs.logTheSuccess();
    return reqs;
}

//==============================================================================
// ARGMAX - Index of maximum value
//==============================================================================

PLATFORM_IMPL(argmax, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    // Check if this is a full reduction (no dimension specified or all dimensions)
    std::vector<LongType> dims;
    if (block.width() > 1) {
        auto axisTensor = INPUT_VARIABLE(1);
        for (LongType i = 0; i < axisTensor->lengthOf(); i++) {
            dims.push_back(axisTensor->e<LongType>(i));
        }
    } else if (block.getIArguments()->size() > 0) {
        for (auto d : *block.getIArguments()) {
            dims.push_back(d);
        }
    }

    bool fullReduction = dims.empty() || (dims.size() == static_cast<size_t>(x->rankOf()));

    if (fullReduction && z->isScalar()) {
        const vDSP_Length n = static_cast<vDSP_Length>(x->lengthOf());

        if (x->dataType() == DataType::FLOAT32) {
            float maxVal;
            vDSP_Length maxIdx;
            vDSP_maxvi(x->bufferAsT<float>(), 1, &maxVal, &maxIdx, n);
            z->p(0, static_cast<LongType>(maxIdx));
        } else if (x->dataType() == DataType::DOUBLE) {
            double maxVal;
            vDSP_Length maxIdx;
            vDSP_maxviD(x->bufferAsT<double>(), 1, &maxVal, &maxIdx, n);
            z->p(0, static_cast<LongType>(maxIdx));
        }
        return Status::OK;
    }

    return Status::KERNEL_FAILURE;
}

PLATFORM_CHECK(argmax, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    std::vector<LongType> dims;
    if (block.width() > 1) {
        auto axisTensor = INPUT_VARIABLE(1);
        for (LongType i = 0; i < axisTensor->lengthOf(); i++) {
            dims.push_back(axisTensor->e<LongType>(i));
        }
    } else if (block.getIArguments()->size() > 0) {
        for (auto d : *block.getIArguments()) {
            dims.push_back(d);
        }
    }

    bool fullReduction = dims.empty() || (dims.size() == static_cast<size_t>(x->rankOf()));

    Requirements reqs("ARGMAX ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, nullptr);
    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);
    reqs.expectTrue(fullReduction && z->isScalar(), "Only full reduction to scalar is supported");

    reqs.logTheSuccess();
    return reqs;
}

//==============================================================================
// ARGMIN - Index of minimum value
//==============================================================================

PLATFORM_IMPL(argmin, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    std::vector<LongType> dims;
    if (block.width() > 1) {
        auto axisTensor = INPUT_VARIABLE(1);
        for (LongType i = 0; i < axisTensor->lengthOf(); i++) {
            dims.push_back(axisTensor->e<LongType>(i));
        }
    } else if (block.getIArguments()->size() > 0) {
        for (auto d : *block.getIArguments()) {
            dims.push_back(d);
        }
    }

    bool fullReduction = dims.empty() || (dims.size() == static_cast<size_t>(x->rankOf()));

    if (fullReduction && z->isScalar()) {
        const vDSP_Length n = static_cast<vDSP_Length>(x->lengthOf());

        if (x->dataType() == DataType::FLOAT32) {
            float minVal;
            vDSP_Length minIdx;
            vDSP_minvi(x->bufferAsT<float>(), 1, &minVal, &minIdx, n);
            z->p(0, static_cast<LongType>(minIdx));
        } else if (x->dataType() == DataType::DOUBLE) {
            double minVal;
            vDSP_Length minIdx;
            vDSP_minviD(x->bufferAsT<double>(), 1, &minVal, &minIdx, n);
            z->p(0, static_cast<LongType>(minIdx));
        }
        return Status::OK;
    }

    return Status::KERNEL_FAILURE;
}

PLATFORM_CHECK(argmin, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    std::vector<LongType> dims;
    if (block.width() > 1) {
        auto axisTensor = INPUT_VARIABLE(1);
        for (LongType i = 0; i < axisTensor->lengthOf(); i++) {
            dims.push_back(axisTensor->e<LongType>(i));
        }
    } else if (block.getIArguments()->size() > 0) {
        for (auto d : *block.getIArguments()) {
            dims.push_back(d);
        }
    }

    bool fullReduction = dims.empty() || (dims.size() == static_cast<size_t>(x->rankOf()));

    Requirements reqs("ARGMIN ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, nullptr);
    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);
    reqs.expectTrue(fullReduction && z->isScalar(), "Only full reduction to scalar is supported");

    reqs.logTheSuccess();
    return reqs;
}

//==============================================================================
// REDUCE_NORM_MAX - max(|x|)  (native reduce_norm_max == reduce::NormMax)
//==============================================================================
// Served case: the whole input reduces to ONE element (output length 1, with or without keepDims,
// whatever axes produced it -- every axis left in the output has size 1, so the result is max|x|
// over the full buffer).  Partial reductions stay native.

PLATFORM_IMPL(reduce_norm_max, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    const int n = static_cast<int>(x->lengthOf());
    if (x->dataType() == DataType::FLOAT32) {
        // CBLAS i?amax returns the 0-based index of the first element of largest magnitude.
        const float* buf = x->bufferAsT<float>();
        z->bufferAsT<float>()[0] = std::abs(buf[cblas_isamax(n, buf, 1)]);
    } else {
        const double* buf = x->bufferAsT<double>();
        z->bufferAsT<double>()[0] = std::abs(buf[cblas_idamax(n, buf, 1)]);
    }
    return Status::OK;
}

PLATFORM_CHECK(reduce_norm_max, ENGINE_ACCELERATE) {
    auto x = INPUT_VARIABLE(0);
    auto z = OUTPUT_VARIABLE(0);

    Requirements reqs("REDUCE_NORM_MAX ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, x, nullptr);
    reqs.expectTrue(accelerateUtils::isContiguous(*x), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);
    reqs.expectTrue(z->dataType() == x->dataType(), TYPE_MSG_OUTPUT);
    reqs.expectTrue(!x->isEmpty() && x->lengthOf() <= std::numeric_limits<int>::max(),
                    "Input must be non-empty with an int-sized length (CBLAS)");
    reqs.expectTrue(z->lengthOf() == 1, "Only a reduction of the whole input to one element is served");

    reqs.logTheSuccess();
    return reqs;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_ACCELERATE
