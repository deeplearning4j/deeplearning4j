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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_stft)

#include <ops/declarable/headers/signal.h>
#include <ops/declarable/helpers/signal.h>

namespace sd {
namespace ops {

// The stft helper addresses the signal, the window and the output through flat offsets of the signal's float type,
// which is right only for dense C-order buffers of that type.
static bool stftIsDenseC(NDArray* arr) {
    sd::LongType expected = 1;
    for (int d = arr->rankOf() - 1; d >= 0; d--) {
        if (arr->sizeAt(d) != 1 && arr->strideAt(d) != expected) return false;
        expected *= arr->sizeAt(d);
    }
    return true;
}

// arr itself when it already is a dense C-order array of `type`; otherwise a dense copy the caller must delete.
static NDArray* stftDenseInput(NDArray* arr, sd::DataType type) {
    if (arr->dataType() == type && stftIsDenseC(arr)) return arr;
    NDArray* copy = arr->dataType() == type ? arr->dup('c') : arr->cast(type);
    if (!stftIsDenseC(copy)) {
        NDArray* repacked = copy->dup('c');
        delete copy;
        copy = repacked;
    }
    return copy;
}

CUSTOM_OP_IMPL(stft, 2, 1, false, 0, -2) {
    auto signal = INPUT_VARIABLE(0);     // [signal_length], [batch, signal_length] or [batch, signal_length, 1]
    auto frameStep = INPUT_VARIABLE(1);  // scalar
    auto output = OUTPUT_VARIABLE(0);

    NDArray* window = nullptr;
    int frameLength = 256;  // Default frame length

    if (block.width() > 2) {
        window = INPUT_VARIABLE(2);
    }
    if (block.width() > 3) {
        auto frameLengthTensor = INPUT_VARIABLE(3);
        REQUIRE_TRUE(frameLengthTensor->lengthOf() == 1, 0, "stft: frame_length must be a scalar, got %lld elements",
                     static_cast<long long>(frameLengthTensor->lengthOf()));
        frameLength = frameLengthTensor->e<int>(0);
    } else if (window != nullptr) {
        frameLength = static_cast<int>(window->lengthOf());
    }

    REQUIRE_TRUE(frameStep->lengthOf() == 1, 0, "stft: frame_step must be a scalar, got %lld elements",
                 static_cast<long long>(frameStep->lengthOf()));
    int frameStepVal = frameStep->e<int>(0);
    bool onesided = block.numI() > 0 ? INT_ARG(0) != 0 : true;

    const int signalRank = signal->rankOf();
    REQUIRE_TRUE(signalRank >= 1 && signalRank <= 3, 0, "stft: signal must be rank 1-3, got rank %i", signalRank);
    REQUIRE_TRUE(signalRank < 3 || signal->sizeAt(2) == 1, 0,
                 "stft: a rank 3 signal must be [batch, signal_length, 1], got a trailing dimension of %lld",
                 static_cast<long long>(signal->sizeAt(2)));
    REQUIRE_TRUE(frameStepVal > 0, 0, "stft: frame_step must be positive, got %i", frameStepVal);
    REQUIRE_TRUE(frameLength > 0, 0, "stft: frame_length must be positive, got %i", frameLength);

    const sd::LongType batchSize = signalRank == 1 ? 1 : signal->sizeAt(0);
    const sd::LongType signalLength = signalRank == 1 ? signal->sizeAt(0) : signal->sizeAt(1);
    REQUIRE_TRUE(signalLength >= frameLength, 0, "stft: signal length %lld is shorter than frame_length %i",
                 static_cast<long long>(signalLength), frameLength);
    REQUIRE_TRUE(window == nullptr || window->lengthOf() == frameLength, 0,
                 "stft: window length must equal frame_length %i, got %lld", frameLength,
                 static_cast<long long>(window == nullptr ? 0 : window->lengthOf()));

    const sd::LongType numFrames = (signalLength - frameLength) / frameStepVal + 1;
    const sd::LongType numBins = onesided ? frameLength / 2 + 1 : frameLength;
    REQUIRE_TRUE(output->rankOf() == 4 && output->sizeAt(0) == batchSize && output->sizeAt(1) == numFrames &&
                     output->sizeAt(2) == numBins && output->sizeAt(3) == 2,
                 0, "stft: output must be [%lld, %lld, %lld, 2]", static_cast<long long>(batchSize),
                 static_cast<long long>(numFrames), static_cast<long long>(numBins));

    // The helper reads and writes the signal's own float type. The window is converted to it, and the result is
    // produced densely in it and assigned into the real output, which is FLOAT32 whatever the signal type is.
    const sd::DataType computeType = signal->dataType();
    NDArray* denseSignal = stftDenseInput(signal, computeType);
    NDArray* denseWindow = window != nullptr ? stftDenseInput(window, computeType) : nullptr;
    NDArray* denseOutput = output;
    if (output->dataType() != computeType || !stftIsDenseC(output)) {
        std::vector<sd::LongType> outputShape = {batchSize, numFrames, numBins, 2};
        denseOutput = new NDArray('c', outputShape, computeType, output->getContext());
    }

    helpers::stft(block.launchContext(), denseSignal, frameStepVal, denseWindow, frameLength, onesided, denseOutput);

    if (denseOutput != output) {
        output->assign(denseOutput);
        delete denseOutput;
    }
    if (denseSignal != signal) delete denseSignal;
    if (denseWindow != nullptr && denseWindow != window) delete denseWindow;

    return sd::Status::OK;
}

DECLARE_SHAPE_FN(stft) {
    auto signalShape = inputShape->at(0);
    auto frameStep = INPUT_VARIABLE(1);

    int frameLength = 256;
    sd::LongType windowLength = -1;

    if (block.width() > 2) {
        windowLength = shape::length(inputShape->at(2));
    }
    if (block.width() > 3) {
        auto frameLengthTensor = INPUT_VARIABLE(3);
        REQUIRE_TRUE(frameLengthTensor->lengthOf() == 1, 0, "stft: frame_length must be a scalar, got %lld elements",
                     static_cast<long long>(frameLengthTensor->lengthOf()));
        frameLength = frameLengthTensor->e<int>(0);
    } else if (windowLength >= 0) {
        frameLength = static_cast<int>(windowLength);
    }

    REQUIRE_TRUE(frameStep->lengthOf() == 1, 0, "stft: frame_step must be a scalar, got %lld elements",
                 static_cast<long long>(frameStep->lengthOf()));
    int frameStepVal = frameStep->e<int>(0);
    bool onesided = block.numI() > 0 ? INT_ARG(0) != 0 : true;

    const int signalRank = static_cast<int>(shape::rank(signalShape));
    REQUIRE_TRUE(signalRank >= 1 && signalRank <= 3, 0, "stft: signal must be rank 1-3, got rank %i", signalRank);
    REQUIRE_TRUE(signalRank < 3 || shape::sizeAt(signalShape, static_cast<sd::LongType>(2)) == 1, 0,
                 "stft: a rank 3 signal must be [batch, signal_length, 1], got a trailing dimension of %lld",
                 static_cast<long long>(shape::sizeAt(signalShape, static_cast<sd::LongType>(2))));
    REQUIRE_TRUE(frameStepVal > 0, 0, "stft: frame_step must be positive, got %i", frameStepVal);
    REQUIRE_TRUE(frameLength > 0, 0, "stft: frame_length must be positive, got %i", frameLength);

    sd::LongType batchSize = signalRank > 1 ? shape::sizeAt(signalShape, static_cast<sd::LongType>(0)) : 1;
    sd::LongType signalLength = signalRank > 1 ?
        shape::sizeAt(signalShape, static_cast<sd::LongType>(1)) :
        shape::sizeAt(signalShape, static_cast<sd::LongType>(0));

    REQUIRE_TRUE(signalLength >= frameLength, 0, "stft: signal length %lld is shorter than frame_length %i",
                 static_cast<long long>(signalLength), frameLength);
    REQUIRE_TRUE(windowLength < 0 || windowLength == frameLength, 0,
                 "stft: window length must equal frame_length %i, got %lld", frameLength,
                 static_cast<long long>(windowLength));

    sd::LongType numFrames = (signalLength - frameLength) / frameStepVal + 1;
    sd::LongType numBins = onesided ? frameLength / 2 + 1 : frameLength;

    // Output: [batch, num_frames, num_bins, 2]
    std::vector<sd::LongType> outputShapeVec = {batchSize, numFrames, numBins, 2};

    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(sd::DataType::FLOAT32, 'c', outputShapeVec));
}

DECLARE_TYPES(stft) {
    // The shape function reads the values of frame_step (input 1) and the optional frame_length (input 3).
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_SPECTRAL);
    getOpDescriptor()->setShapeValueInputs({1, 3});
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_INTS})
        ->setAllowedInputTypes(2, {ALL_FLOATS})  // window (optional)
        ->setAllowedInputTypes(3, {ALL_INTS})    // frame_length (optional)
        ->setAllowedOutputTypes({ALL_FLOATS});
}

}  // namespace ops
}  // namespace sd

#endif
