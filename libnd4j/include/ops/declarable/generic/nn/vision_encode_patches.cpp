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
// @author Adam Gibson
//
// vision_encode_patches: ViT-style patch extraction from images.
// Splits an image into non-overlapping patches and flattens each patch
// into a 1-D feature vector. This is the first step of ViT-style vision
// encoding used in VLMs such as LLaVA, Idefics, and SmolDocling.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_vision_encode_patches)

#include <ops/declarable/headers/vlm.h>
#include <helpers/ShapeUtils.h>
#include <execution/Threads.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
// vision_encode_patches
//
// Input:
//   0: image  [batch, channels, height, width]  — input image(s)
// Int args:
//   0: patch_size  — size of each square patch (e.g. 14)
//   1: hidden_dim  — unused in the extract step; kept for API symmetry with
//                    downstream projection ops (default: 0 = patch_size^2 * channels)
// Outputs:
//   0: patches [batch, num_patches, patch_size*patch_size*channels]
//   1: num_patches_per_image  — INT64 scalar (= (H/patch_size)*(W/patch_size))
//////////////////////////////////////////////////////////////////////////
template <typename T>
static Status vision_encode_patches_impl(NDArray* image, NDArray* patches, NDArray* numPatchesOut,
                                          int patchSize) {
    const LongType batch    = image->sizeAt(0);
    const LongType channels = image->sizeAt(1);
    const LongType height   = image->sizeAt(2);
    const LongType width    = image->sizeAt(3);

    const LongType numPatchesH = height / patchSize;
    const LongType numPatchesW = width  / patchSize;
    const LongType numPatches  = numPatchesH * numPatchesW;

    // Write the scalar num_patches output
    double numPatchesVal = static_cast<double>(numPatches);
    numPatchesOut->assign(numPatchesVal);

    // The loop below runs on the host: the image is read from, and the patches written to, their primary buffers, so
    // both are made current there first and the patches are marked updated on it after (a device backend then syncs
    // them on use).
    NDArray::preparePrimaryUse({patches}, {image});

    // bufferAsT() is already shifted to each view's base, so every offset below is a coordinate times that operand's
    // own stride: a strided, permuted or F-order image view, or a caller-provided output view, is read and written at
    // its logical elements rather than as a dense C-order buffer.
    const T* imageBuf = image->bufferAsT<T>();
    T* patchesBuf     = patches->bufferAsT<T>();

    const LongType imageStrideB = image->strideAt(0);
    const LongType imageStrideC = image->strideAt(1);
    const LongType imageStrideH = image->strideAt(2);
    const LongType imageStrideW = image->strideAt(3);

    const LongType patchStrideB = patches->strideAt(0);
    const LongType patchStrideP = patches->strideAt(1);
    const LongType patchStrideF = patches->strideAt(2);

    auto images = PRAGMA_THREADS_FOR {
    for (auto b = start; b < stop; ++b) {
        for (LongType ph = 0; ph < numPatchesH; ++ph) {
            for (LongType pw = 0; pw < numPatchesW; ++pw) {
                // Patch (ph, pw) of image b is row ph * numPatchesW + pw of the output, its features in (c, i, j) order.
                const LongType patchIdx  = ph * numPatchesW + pw;
                const LongType outBase   = b * patchStrideB + patchIdx * patchStrideP;

                for (LongType c = 0; c < channels; ++c) {
                    for (LongType i = 0; i < patchSize; ++i) {
                        const LongType inRow     = ph * patchSize + i;
                        const LongType inBase    = b * imageStrideB + c * imageStrideC + inRow * imageStrideH
                                                    + (pw * patchSize) * imageStrideW;
                        const LongType patchBase = outBase + ((c * patchSize + i) * patchSize) * patchStrideF;
                        PRAGMA_OMP_SIMD
                        for (LongType j = 0; j < patchSize; ++j) {
                            patchesBuf[patchBase + j * patchStrideF] = imageBuf[inBase + j * imageStrideW];
                        }
                    }
                }
            }
        }
    }
    };
    samediff::Threads::parallel_tad(images, 0, batch);

    NDArray::registerPrimaryUse({patches}, {image});

    return Status::OK;
}

CUSTOM_OP_IMPL(vision_encode_patches, 1, 2, false, 0, 2) {
    auto image = INPUT_VARIABLE(0);
    auto patches = OUTPUT_VARIABLE(0);
    auto numPatchesOut = OUTPUT_VARIABLE(1);

    REQUIRE_TRUE(image->rankOf() == 4, 0,
        "vision_encode_patches: expected 4-D image [batch, channels, H, W], got rank %d",
        image->rankOf());

    int patchSize = INT_ARG(0);
    // INT_ARG(1) is hidden_dim — not used in patch extraction

    REQUIRE_TRUE(patchSize > 0, 0,
        "vision_encode_patches: patch_size must be positive, got %d", patchSize);

    const LongType height = image->sizeAt(2);
    const LongType width  = image->sizeAt(3);

    REQUIRE_TRUE(height % patchSize == 0 && width % patchSize == 0, 0,
        "vision_encode_patches: image dimensions (%lld x %lld) must be divisible by "
        "patch_size (%d)", (long long)height, (long long)width, patchSize);

    auto imageType = image->dataType();
    BUILD_SINGLE_SELECTOR(imageType, return vision_encode_patches_impl,
                          (image, patches, numPatchesOut, patchSize), SD_FLOAT_TYPES);
}

DECLARE_SHAPE_FN(vision_encode_patches) {
    auto inShape  = inputShape->at(0);
    auto dtype    = ArrayOptions::dataType(inShape);

    int patchSize = INT_ARG(0);

    const LongType batch    = shape::sizeAt(inShape, static_cast<LongType>(0));
    const LongType channels = shape::sizeAt(inShape, static_cast<LongType>(1));
    const LongType height   = shape::sizeAt(inShape, static_cast<LongType>(2));
    const LongType width    = shape::sizeAt(inShape, static_cast<LongType>(3));

    const LongType numPatches = (height / patchSize) * (width / patchSize);
    const LongType patchDim   = channels * patchSize * patchSize;

    // Output 0: [batch, num_patches, patch_dim]
    auto patchShape = ConstantShapeHelper::getInstance().createShapeInfo(
        dtype, 'c', {batch, numPatches, patchDim});

    // Output 1: scalar INT64
    auto numPatchesShape = ConstantShapeHelper::getInstance().scalarShapeInfo(DataType::INT64);

    return SHAPELIST(patchShape, numPatchesShape);
}

DECLARE_TYPES(vision_encode_patches) {
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->setAllowedOutputTypes(1, {DataType::INT64});
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_vision_encode_patches)
