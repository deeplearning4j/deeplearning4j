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
// Apple Accelerate framework - Utility operations via vDSP
// Provides reverse, sort, ramp, fill, polynomial, and other utility ops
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
// REVERSE - Reverse array elements
//==============================================================================

PLATFORM_IMPL(reverse, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    // Get dimensions to reverse along (default: all)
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

    // For 1D array or full reverse
    if (input->rankOf() == 1 || dims.empty()) {
        const vDSP_Length n = static_cast<vDSP_Length>(input->lengthOf());

        if (input->dataType() == DataType::FLOAT32) {
            // Copy to output first
            if (output != input) {
                output->assign(input);
            }
            // vDSP_vrvrs reverses in place
            vDSP_vrvrs(output->bufferAsT<float>(), 1, n);
        } else if (input->dataType() == DataType::DOUBLE) {
            if (output != input) {
                output->assign(input);
            }
            vDSP_vrvrsD(output->bufferAsT<double>(), 1, n);
        }
        return Status::OK;
    }

    // For multi-dimensional, fall back
    return Status::KERNEL_FAILURE;
}

PLATFORM_CHECK(reverse, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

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

    Requirements reqs("REVERSE ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, input, output);
    reqs.expectTrue(accelerateUtils::isContiguous(*input), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isContiguous(*output), EWS_MSG_OUTPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(input->dataType()), TYPE_MSG_INPUT0);
    // Only support 1D or full reverse
    reqs.expectTrue(input->rankOf() == 1 || dims.empty(), "Only 1D or full reverse supported");

    reqs.logTheSuccess();
    return reqs;
}

//==============================================================================
// LEGACY_SORT - whole-buffer sort; B_ARG(0) = descending (native legacy_sort)
//==============================================================================

PLATFORM_IMPL(legacy_sort, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    const bool descending = block.getBArguments()->size() > 0 && B_ARG(0);

    // For 1D array
    if (input->rankOf() == 1) {
        const vDSP_Length n = static_cast<vDSP_Length>(input->lengthOf());

        // Copy to output first unless the op runs in place (same rule as native copyUnlessAliased)
        if (input != output && input->buffer() != output->buffer()) {
            output->assign(input);
        }

        if (input->dataType() == DataType::FLOAT32) {
            if (descending) {
                vDSP_vsort(output->bufferAsT<float>(), n, -1);  // -1 for descending
            } else {
                vDSP_vsort(output->bufferAsT<float>(), n, 1);   // 1 for ascending
            }
        } else if (input->dataType() == DataType::DOUBLE) {
            if (descending) {
                vDSP_vsortD(output->bufferAsT<double>(), n, -1);
            } else {
                vDSP_vsortD(output->bufferAsT<double>(), n, 1);
            }
        }
        return Status::OK;
    }

    return Status::KERNEL_FAILURE;
}

PLATFORM_CHECK(legacy_sort, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    Requirements reqs("LEGACY_SORT ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, input, output);
    reqs.expectTrue(accelerateUtils::isContiguous(*input), EWS_MSG_INPUT0);
    reqs.expectTrue(accelerateUtils::isContiguous(*output), EWS_MSG_OUTPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(input->dataType()), TYPE_MSG_INPUT0);
    reqs.expectTrue(output->dataType() == input->dataType(), TYPE_MSG_OUTPUT);
    reqs.expectTrue(input->rankOf() == 1 && output->rankOf() == 1 && output->lengthOf() == input->lengthOf(),
                    "Only 1D sort supported");

    reqs.logTheSuccess();
    return reqs;
}

//==============================================================================
// LINSPACE - Generate linearly spaced values (like ramp)
//==============================================================================

//==============================================================================
// FILL - Fill array with constant value
//==============================================================================

PLATFORM_IMPL(fill, ENGINE_ACCELERATE) {
    auto output = OUTPUT_VARIABLE(0);

    double value = T_ARG(0);
    const vDSP_Length n = static_cast<vDSP_Length>(output->lengthOf());

    if (output->dataType() == DataType::FLOAT32) {
        float valF = static_cast<float>(value);
        vDSP_vfill(&valF, output->bufferAsT<float>(), 1, n);
    } else if (output->dataType() == DataType::DOUBLE) {
        vDSP_vfillD(&value, output->bufferAsT<double>(), 1, n);
    }

    return Status::OK;
}

PLATFORM_CHECK(fill, ENGINE_ACCELERATE) {
    auto output = OUTPUT_VARIABLE(0);

    Requirements reqs("FILL ACCELERATE");
    accelerateUtils::checkAccelerateRequirements(reqs, block, nullptr, output);
    reqs.expectTrue(accelerateUtils::isContiguous(*output), EWS_MSG_OUTPUT0);
    reqs.expectTrue(accelerateUtils::isAccelerateSupported(output->dataType()), TYPE_MSG_OUTPUT0);
    reqs.expectTrue(block.getTArguments()->size() >= 1, "Need fill value T argument");

    reqs.logTheSuccess();
    return reqs;
}

//==============================================================================
// POLYNOMIAL - Evaluate polynomial: y = c0 + c1*x + c2*x^2 + ...
//==============================================================================

//==============================================================================
// INTERP - Linear interpolation
//==============================================================================

//==============================================================================
// HAMMING_DISTANCE - Hamming distance between two arrays
//==============================================================================

//==============================================================================
// COSINE_DISTANCE - Cosine distance: 1 - cos_similarity
//==============================================================================

//==============================================================================
// EUCLIDEAN_DISTANCE - Euclidean distance (L2)
//==============================================================================

//==============================================================================
// MANHATTAN_DISTANCE - Manhattan distance (L1)
//==============================================================================

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_ACCELERATE
