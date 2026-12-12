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

#include <ops/declarable/helpers/audio.h>
#include <helpers/PointersManager.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <math/templatemath.h>
#include <system/op_boilerplate.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <cuda_runtime.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sd {
namespace ops {
namespace helpers {

// Device functions for mel conversion
SD_DEVICE SD_INLINE double d_hzToMel(double hz) {
    return 2595.0 * sd::math::sd_log10_raw(1.0 + hz / 700.0);
}

SD_DEVICE SD_INLINE double d_melToHz(double mel) {
    return 700.0 * (pow(10.0, mel / 2595.0) - 1.0);
}

// The kernels below address every operand through one flat index (b * numSamples + i, k * numFrames + f, ...), which is
// right only for a dense C-order buffer of the kernel's own float type T. An operand that is a strided view, F-ordered or
// of another float type is repacked into such a buffer first (an input), or produced in one and then assigned into the
// real array (an output). aWeighting is the stride-aware pattern and needs none of this.
static bool audioIsDenseC(NDArray* arr) {
    LongType expected = 1;
    for (int d = arr->rankOf() - 1; d >= 0; d--) {
        if (arr->sizeAt(d) != 1 && arr->strideAt(d) != expected) return false;
        expected *= arr->sizeAt(d);
    }
    return true;
}

static NDArray* audioDenseInput(NDArray* arr, DataType type) {
    if (arr->dataType() == type && audioIsDenseC(arr)) return arr;
    NDArray* copy = arr->dataType() == type ? arr->dup('c') : arr->cast(type);
    if (!audioIsDenseC(copy)) {
        NDArray* repacked = copy->dup('c');
        delete copy;
        copy = repacked;
    }
    return copy;
}

static NDArray* audioDenseOutput(NDArray* arr, DataType type) {
    if (arr->dataType() == type && audioIsDenseC(arr)) return arr;
    std::vector<LongType> shapeVector(arr->rankOf());
    for (int d = 0; d < arr->rankOf(); d++) shapeVector[d] = arr->sizeAt(d);
    return new NDArray('c', shapeVector, type, arr->getContext());
}

// Converts a densely produced result into the real output and releases what the dense helpers allocated.
static void audioFinish(NDArray* input, NDArray* denseInput, NDArray* output, NDArray* denseOutput) {
    if (denseOutput != output) {
        output->assign(denseOutput);
        delete denseOutput;
    }
    if (input != nullptr && denseInput != input) delete denseInput;
}

// ======================== Mel Filterbank ========================

template <typename T>
SD_KERNEL void melFilterbankKernel(T* output, int numMelBins, int numFreqBins, int fftSize,
                                    int sampleRate, double lowerMel, double upperMel) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const sd::LongType total = static_cast<sd::LongType>(numMelBins) * numFreqBins;
    if (idx >= total) return;

    const auto m = idx / numFreqBins;
    const auto k = idx % numFreqBins;

    double melStep = (upperMel - lowerMel) / (numMelBins + 1);
    double fLeft = d_melToHz(lowerMel + m * melStep) * fftSize / sampleRate;
    double fCenter = d_melToHz(lowerMel + (m + 1) * melStep) * fftSize / sampleRate;
    double fRight = d_melToHz(lowerMel + (m + 2) * melStep) * fftSize / sampleRate;

    double freq = static_cast<double>(k);
    T val = 0;

    if (freq >= fLeft && freq <= fCenter && fCenter > fLeft) {
        val = static_cast<T>((freq - fLeft) / (fCenter - fLeft));
    } else if (freq > fCenter && freq <= fRight && fRight > fCenter) {
        val = static_cast<T>((fRight - freq) / (fRight - fCenter));
    }

    output[idx] = val;
}

template <typename T>
static void melFilterbank_(LaunchContext* context, int numMelBins, int fftSize,
                            int sampleRate, double lowerEdgeHz, double upperEdgeHz,
                            NDArray* output) {
    const int numFreqBins = fftSize / 2 + 1;
    double lowerMel = 2595.0 * sd::math::sd_log10_raw(1.0 + lowerEdgeHz / 700.0);
    double upperMel = 2595.0 * sd::math::sd_log10_raw(1.0 + upperEdgeHz / 700.0);

    const auto total = numMelBins * numFreqBins;
    dim3 launchDims = getLaunchDims("audio");
    const int numBlocks = (total + launchDims.y - 1) / launchDims.y;

    melFilterbankKernel<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
        reinterpret_cast<T*>(output->specialBuffer()),
        numMelBins, numFreqBins, fftSize, sampleRate, lowerMel, upperMel);
}

void melFilterbank(LaunchContext* context, int numMelBins, int fftSize,
                    int sampleRate, double lowerEdgeHz, double upperEdgeHz,
                    NDArray* output) {
    NDArray* out = audioDenseOutput(output, output->dataType());
    NDArray::prepareSpecialUse({out}, {});
    BUILD_SINGLE_SELECTOR(out->dataType(), melFilterbank_,
                          (context, numMelBins, fftSize, sampleRate, lowerEdgeHz, upperEdgeHz, out),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({out}, {});
    audioFinish(nullptr, nullptr, output, out);
}

// ======================== Pre-Emphasis ========================

template <typename T>
SD_KERNEL void preEmphasisKernel(const T* input, T* output,
                                  sd::LongType batchSize, sd::LongType numSamples,
                                  T coefficient) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const sd::LongType total = batchSize * numSamples;
    if (idx >= total) return;

    const auto b = idx / numSamples;
    const auto i = idx % numSamples;

    if (i == 0) {
        output[idx] = input[idx];
    } else {
        output[idx] = input[idx] - coefficient * input[idx - 1];
    }
}

template <typename T>
static void preEmphasis_(LaunchContext* context, NDArray* input,
                          double coefficient, NDArray* output) {
    // the last axis is the sample axis; every leading axis is batch (rank 1: one signal, rank 3 and up: flattened)
    const auto inputRank = input->rankOf();
    const auto numSamples = input->sizeAt(inputRank - 1);
    const auto batchSize = numSamples > 0 ? input->lengthOf() / numSamples : 0;

    const auto total = batchSize * numSamples;
    dim3 launchDims = getLaunchDims("audio");
    const int numBlocks = (total + launchDims.y - 1) / launchDims.y;

    preEmphasisKernel<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(input->specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        batchSize, numSamples, static_cast<T>(coefficient));
}

void preEmphasis(LaunchContext* context, NDArray* input,
                  double coefficient, NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    NDArray::prepareSpecialUse({out}, {in});
    BUILD_SINGLE_SELECTOR(in->dataType(), preEmphasis_,
                          (context, in, coefficient, out),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({out}, {in});
    audioFinish(input, in, output, out);
}

// ======================== Audio Normalize ========================

template <typename T>
SD_KERNEL void audioNormalizeKernel(const T* input, T* output,
                                     sd::LongType batchSize, sd::LongType numSamples,
                                     T targetLevel, bool useRms) {
    // Each block handles one batch element
    const auto b = blockIdx.x;
    if (b >= batchSize) return;

    extern __shared__ char sharedMem[];
    T* sharedVal = reinterpret_cast<T*>(sharedMem);

    const T* batchInput = input + b * numSamples;
    T* batchOutput = output + b * numSamples;

    // Compute level (peak or RMS)
    T localVal = 0;
    for (sd::LongType i = threadIdx.x; i < numSamples; i += blockDim.x) {
        T val = batchInput[i];
        if (useRms) {
            localVal += val * val;
        } else {
            T absVal = (val >= 0) ? val : -val;
            if (absVal > localVal) localVal = absVal;
        }
    }

    sharedVal[threadIdx.x] = localVal;
    __syncthreads();

    // Reduce
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (useRms) {
                sharedVal[threadIdx.x] += sharedVal[threadIdx.x + stride];
            } else {
                T other = sharedVal[threadIdx.x + stride];
                if (other > sharedVal[threadIdx.x]) sharedVal[threadIdx.x] = other;
            }
        }
        __syncthreads();
    }

    T currentLevel = sharedVal[0];
    if (useRms) currentLevel = sqrt(currentLevel / static_cast<T>(numSamples));

    // the guard is compared at double: T(1e-10) is not representable in every float storage type
    T scale = (static_cast<double>(currentLevel) > 1e-10) ? targetLevel / currentLevel : static_cast<T>(0);

    // Apply normalization
    for (sd::LongType i = threadIdx.x; i < numSamples; i += blockDim.x) {
        batchOutput[i] = batchInput[i] * scale;
    }
}

template <typename T>
static void audioNormalize_(LaunchContext* context, NDArray* input,
                             double targetLevel, bool useRms,
                             NDArray* output) {
    // the last axis is the sample axis; every leading axis is batch (rank 1: one signal, rank 3 and up: flattened)
    const auto inputRank = input->rankOf();
    const auto numSamples = input->sizeAt(inputRank - 1);
    const auto batchSize = numSamples > 0 ? input->lengthOf() / numSamples : 0;

    dim3 launchDims = getLaunchDims("audio");
    const int sharedMemSize = launchDims.y * sizeof(T);

    // grid = batchSize (one block per batch element, data-driven), block+shmem from launchDims
    audioNormalizeKernel<T><<<batchSize, launchDims.y, sharedMemSize, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(input->specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        batchSize, numSamples, static_cast<T>(targetLevel), useRms);
}

void audioNormalize(LaunchContext* context, NDArray* input,
                     double targetLevel, bool useRms,
                     NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    NDArray::prepareSpecialUse({out}, {in});
    BUILD_SINGLE_SELECTOR(in->dataType(), audioNormalize_,
                          (context, in, targetLevel, useRms, out),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({out}, {in});
    audioFinish(input, in, output, out);
}

// ======================== A-Weighting ========================

template <typename T>
SD_KERNEL void aWeightingKernel(const T* frequencies, const sd::LongType* xShapeInfo, T* output,
                                const sd::LongType* zShapeInfo, sd::LongType length) {
    // Logical index -> each operand's own coordinates and strides (the CPU helper's mapping), over a
    // grid-stride loop.
    const auto xRank = shape::rank(xShapeInfo);
    const auto zRank = shape::rank(zShapeInfo);
    const auto xShape = shape::shapeOf(xShapeInfo);
    const auto zShape = shape::shapeOf(zShapeInfo);
    const auto xStrides = shape::stride(xShapeInfo);
    const auto zStrides = shape::stride(zShapeInfo);
    const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

    for (sd::LongType linearIndex = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         linearIndex < length; linearIndex += step) {
        sd::LongType coords[SD_MAX_RANK];
        sd::LongType xOffset = 0;
        sd::LongType zOffset = 0;
        INDEX2COORDS(linearIndex, xRank, xShape, coords);
        COORDS2INDEX(xRank, xStrides, coords, xOffset);
        INDEX2COORDS(linearIndex, zRank, zShape, coords);
        COORDS2INDEX(zRank, zStrides, coords, zOffset);

        double f = static_cast<double>(frequencies[xOffset]);
        double f2 = f * f;

        double num = 12194.0 * 12194.0 * f2 * f2;
        double den = (f2 + 20.6 * 20.6) *
                     sqrt((f2 + 107.7 * 107.7) * (f2 + 737.9 * 737.9)) *
                     (f2 + 12194.0 * 12194.0);

        double ra = (den > 1e-30) ? num / den : 0.0;
        double aWeight = (ra > 1e-30) ? 20.0 * sd::math::sd_log10_raw(ra) + 2.0 : -100.0;

        output[zOffset] = static_cast<T>(aWeight);
    }
}

template <typename T>
static void aWeighting_(LaunchContext* context, NDArray* frequencies,
                         NDArray* output) {
    const auto length = frequencies->lengthOf();
    if (length == 0) return;
    dim3 launchDims = getLaunchDims("audio");
    const int numBlocks = (length + launchDims.y - 1) / launchDims.y;

    aWeightingKernel<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(frequencies->specialBuffer()), frequencies->specialShapeInfo(),
        reinterpret_cast<T*>(output->specialBuffer()), output->specialShapeInfo(),
        length);
}

void aWeighting(LaunchContext* context, NDArray* frequencies,
                 NDArray* output) {
    NDArray::prepareSpecialUse({output}, {frequencies});
    BUILD_SINGLE_SELECTOR(frequencies->dataType(), aWeighting_,
                          (context, frequencies, output),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {frequencies});
}

// ======================== Zero Crossing Rate ========================

template <typename T>
SD_KERNEL void zeroCrossingRateKernel(const T* input, T* output,
                                       sd::LongType batchSize, sd::LongType numSamples,
                                       int frameLength, int hopLength, sd::LongType numFrames) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const sd::LongType total = batchSize * numFrames;
    if (idx >= total) return;

    const auto b = idx / numFrames;
    const auto f = idx % numFrames;
    sd::LongType frameStart = f * hopLength;

    int crossings = 0;
    for (int i = 1; i < frameLength; i++) {
        T curr = input[b * numSamples + frameStart + i];
        T prev = input[b * numSamples + frameStart + i - 1];
        if ((curr >= 0 && prev < 0) || (curr < 0 && prev >= 0)) {
            crossings++;
        }
    }

    output[idx] = static_cast<T>(crossings) / static_cast<T>(frameLength - 1);
}

template <typename T>
static void zeroCrossingRate_(LaunchContext* context, NDArray* input,
                               int frameLength, int hopLength,
                               NDArray* output) {
    const auto inputRank = input->rankOf();
    const bool hasBatch = inputRank == 2;
    const auto batchSize = hasBatch ? input->sizeAt(0) : 1;
    const auto numSamples = hasBatch ? input->sizeAt(1) : input->sizeAt(0);
    const auto numFrames = (numSamples - frameLength) / hopLength + 1;

    const auto total = batchSize * numFrames;
    dim3 launchDims = getLaunchDims("audio");
    const int numBlocks = (total + launchDims.y - 1) / launchDims.y;

    zeroCrossingRateKernel<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(input->specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        batchSize, numSamples, frameLength, hopLength, numFrames);
}

void zeroCrossingRate(LaunchContext* context, NDArray* input,
                       int frameLength, int hopLength,
                       NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    NDArray::prepareSpecialUse({out}, {in});
    BUILD_SINGLE_SELECTOR(in->dataType(), zeroCrossingRate_,
                          (context, in, frameLength, hopLength, out),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({out}, {in});
    audioFinish(input, in, output, out);
}

// ======================== Spectral Centroid ========================

template <typename T>
SD_KERNEL void spectralCentroidKernel(const T* input, T* output,
                                       sd::LongType batchSize, sd::LongType numFreqBins,
                                       sd::LongType numFrames, T freqScale) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const sd::LongType total = batchSize * numFrames;
    if (idx >= total) return;

    const auto b = idx / numFrames;
    const auto f = idx % numFrames;

    T weightedSum = 0;
    T magnitudeSum = 0;

    for (sd::LongType k = 0; k < numFreqBins; k++) {
        T mag = input[b * numFreqBins * numFrames + k * numFrames + f];
        T freq = static_cast<T>(k) * freqScale;
        weightedSum += freq * mag;
        magnitudeSum += mag;
    }

    // the guard is compared at double: T(1e-10) is not representable in every float storage type
    output[idx] = (static_cast<double>(magnitudeSum) > 1e-10) ? weightedSum / magnitudeSum : static_cast<T>(0);
}

template <typename T>
static void spectralCentroid_(LaunchContext* context, NDArray* input,
                               int sampleRate, int fftSize,
                               NDArray* output) {
    const auto batchSize = input->sizeAt(0);
    const auto numFreqBins = input->sizeAt(1);
    const auto numFrames = input->sizeAt(2);
    const T freqScale = static_cast<T>(sampleRate) / static_cast<T>(fftSize);

    const auto total = batchSize * numFrames;
    dim3 launchDims = getLaunchDims("audio");
    const int numBlocks = (total + launchDims.y - 1) / launchDims.y;

    spectralCentroidKernel<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(input->specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        batchSize, numFreqBins, numFrames, freqScale);
}

void spectralCentroid(LaunchContext* context, NDArray* input,
                       int sampleRate, int fftSize,
                       NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    NDArray::prepareSpecialUse({out}, {in});
    BUILD_SINGLE_SELECTOR(in->dataType(), spectralCentroid_,
                          (context, in, sampleRate, fftSize, out),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({out}, {in});
    audioFinish(input, in, output, out);
}

// ======================== Spectral Rolloff ========================

template <typename T>
SD_KERNEL void spectralRolloffKernel(const T* input, T* output,
                                      sd::LongType batchSize, sd::LongType numFreqBins,
                                      sd::LongType numFrames, T freqScale, T threshold) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const sd::LongType total = batchSize * numFrames;
    if (idx >= total) return;

    const auto b = idx / numFrames;
    const auto f = idx % numFrames;

    T totalEnergy = 0;
    for (sd::LongType k = 0; k < numFreqBins; k++) {
        totalEnergy += input[b * numFreqBins * numFrames + k * numFrames + f];
    }

    T cumulativeEnergy = 0;
    T rolloffFreq = 0;
    for (sd::LongType k = 0; k < numFreqBins; k++) {
        cumulativeEnergy += input[b * numFreqBins * numFrames + k * numFrames + f];
        if (cumulativeEnergy >= threshold * totalEnergy) {
            rolloffFreq = static_cast<T>(k) * freqScale;
            break;
        }
    }

    output[idx] = rolloffFreq;
}

template <typename T>
static void spectralRolloff_(LaunchContext* context, NDArray* input,
                              int sampleRate, int fftSize, double rolloffPercent,
                              NDArray* output) {
    const auto batchSize = input->sizeAt(0);
    const auto numFreqBins = input->sizeAt(1);
    const auto numFrames = input->sizeAt(2);
    const T freqScale = static_cast<T>(sampleRate) / static_cast<T>(fftSize);

    const auto total = batchSize * numFrames;
    dim3 launchDims = getLaunchDims("audio");
    const int numBlocks = (total + launchDims.y - 1) / launchDims.y;

    spectralRolloffKernel<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(input->specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        batchSize, numFreqBins, numFrames, freqScale, static_cast<T>(rolloffPercent));
}

void spectralRolloff(LaunchContext* context, NDArray* input,
                      int sampleRate, int fftSize, double rolloffPercent,
                      NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    NDArray::prepareSpecialUse({out}, {in});
    BUILD_SINGLE_SELECTOR(in->dataType(), spectralRolloff_,
                          (context, in, sampleRate, fftSize, rolloffPercent, out),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({out}, {in});
    audioFinish(input, in, output, out);
}

// ======================== Chroma Features ========================

template <typename T>
SD_KERNEL void chromaFeaturesKernel(const T* input, T* output,
                                     sd::LongType batchSize, sd::LongType numFreqBins,
                                     sd::LongType numFrames, int numChroma,
                                     int sampleRate, int fftSize) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const sd::LongType total = batchSize * numChroma * numFrames;
    if (idx >= total) return;

    const auto b = idx / (numChroma * numFrames);
    const auto cf = idx % (numChroma * numFrames);
    const auto c = cf / numFrames;
    const auto f = cf % numFrames;

    T sum = 0;
    for (sd::LongType k = 1; k < numFreqBins; k++) {
        double freqHz = static_cast<double>(k) * sampleRate / fftSize;
        // numChroma * log2(freq/refFreq) mod numChroma: the octave is split into numChroma bins (12: semitones)
        double semitone = static_cast<double>(numChroma) * sd::math::sd_log2_raw(freqHz / 261.63);
        int chromaBin = sd::sd_cast<double, int>(fmod(semitone + 100.0 * numChroma, static_cast<double>(numChroma)));
        if (chromaBin < 0) chromaBin += numChroma;
        chromaBin = chromaBin % numChroma;

        if (chromaBin == c) {
            sum += input[b * numFreqBins * numFrames + k * numFrames + f];
        }
    }

    output[idx] = sum;
}

template <typename T>
static void chromaFeatures_(LaunchContext* context, NDArray* input,
                             int sampleRate, int fftSize, int numChroma,
                             NDArray* output) {
    const auto batchSize = input->sizeAt(0);
    const auto numFreqBins = input->sizeAt(1);
    const auto numFrames = input->sizeAt(2);

    const auto total = batchSize * numChroma * numFrames;
    dim3 launchDims = getLaunchDims("audio");
    const int numBlocks = (total + launchDims.y - 1) / launchDims.y;

    chromaFeaturesKernel<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(input->specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        batchSize, numFreqBins, numFrames, numChroma, sampleRate, fftSize);
}

void chromaFeatures(LaunchContext* context, NDArray* input,
                     int sampleRate, int fftSize, int numChroma,
                     NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    NDArray::prepareSpecialUse({out}, {in});
    BUILD_SINGLE_SELECTOR(in->dataType(), chromaFeatures_,
                          (context, in, sampleRate, fftSize, numChroma, out),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({out}, {in});
    audioFinish(input, in, output, out);
}

// ======================== Mel Spectrogram ========================
// Fused CUDA kernel: each thread computes one output element (b, m, f).
// DFT power spectrum with Hann window + mel filterbank dot product, all on device.

template <typename T>
SD_KERNEL void melSpectrogramKernelFull(const T* input, T* output,
                                         sd::LongType batchSize, sd::LongType numSamples,
                                         int fftSize, int hopLength,
                                         int numMelBins, int numFreqBins,
                                         sd::LongType numFrames, int sampleRate,
                                         double lowerMel, double upperMel,
                                         double power) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const sd::LongType total = batchSize * numMelBins * numFrames;
    if (idx >= total) return;

    const auto b = idx / (numMelBins * numFrames);
    const auto mf = idx % (numMelBins * numFrames);
    const auto m = mf / numFrames;
    const auto f = mf % numFrames;

    const sd::LongType frameStart = f * hopLength;

    double melStep = (upperMel - lowerMel) / (numMelBins + 1);
    double fLeft   = d_melToHz(lowerMel + m * melStep) * fftSize / sampleRate;
    double fCenter = d_melToHz(lowerMel + (m + 1) * melStep) * fftSize / sampleRate;
    double fRight  = d_melToHz(lowerMel + (m + 2) * melStep) * fftSize / sampleRate;

    T melSum = 0;
    for (int k = 0; k < numFreqBins; k++) {
        T sumReal = 0, sumImag = 0;
        for (int n = 0; n < fftSize; n++) {
            T hann = static_cast<T>(0.5 * (1.0 - cos(2.0 * M_PI * n / fftSize)));
            T val = input[b * numSamples + frameStart + n] * hann;
            double angle = -2.0 * M_PI * k * n / fftSize;
            sumReal += val * static_cast<T>(cos(angle));
            sumImag += val * static_cast<T>(sin(angle));
        }
        T mag = sd::math::sd_sqrt<T, T>(sumReal * sumReal + sumImag * sumImag);
        T powerVal = (power == 2.0) ? mag * mag : static_cast<T>(::pow(static_cast<double>(mag), power));

        double freq = static_cast<double>(k);
        T weight = 0;
        if (freq >= fLeft && freq <= fCenter && fCenter > fLeft)
            weight = static_cast<T>((freq - fLeft) / (fCenter - fLeft));
        else if (freq > fCenter && freq <= fRight && fRight > fCenter)
            weight = static_cast<T>((fRight - freq) / (fRight - fCenter));

        melSum += weight * powerVal;
    }

    output[b * numMelBins * numFrames + m * numFrames + f] = melSum;
}

template <typename T>
static void melSpectrogram_(LaunchContext* context, NDArray* input,
                             int sampleRate, int fftSize, int hopLength, int numMelBins,
                             double lowerEdgeHz, double upperEdgeHz, double power,
                             NDArray* output) {
    const auto inputRank = input->rankOf();
    const bool hasBatch = inputRank == 2;
    const auto batchSize = hasBatch ? input->sizeAt(0) : 1;
    const auto numSamples = hasBatch ? input->sizeAt(1) : input->sizeAt(0);
    const int numFreqBins = fftSize / 2 + 1;
    const auto numFrames = (numSamples - fftSize) / hopLength + 1;

    double lowerMel = 2595.0 * sd::math::sd_log10_raw(1.0 + lowerEdgeHz / 700.0);
    double upperMel = 2595.0 * sd::math::sd_log10_raw(1.0 + upperEdgeHz / 700.0);

    const auto total = batchSize * numMelBins * numFrames;
    dim3 launchDims = getLaunchDims("audio");
    const int numBlocks = (total + launchDims.y - 1) / launchDims.y;

    melSpectrogramKernelFull<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(input->specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        batchSize, numSamples, fftSize, hopLength,
        numMelBins, numFreqBins, numFrames, sampleRate,
        lowerMel, upperMel, power);
}

void melSpectrogram(LaunchContext* context, NDArray* input,
                     int sampleRate, int fftSize, int hopLength, int numMelBins,
                     double lowerEdgeHz, double upperEdgeHz, double power,
                     NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    NDArray::prepareSpecialUse({out}, {in});
    BUILD_SINGLE_SELECTOR(in->dataType(), melSpectrogram_,
                          (context, in, sampleRate, fftSize, hopLength, numMelBins,
                           lowerEdgeHz, upperEdgeHz, power, out),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({out}, {in});
    audioFinish(input, in, output, out);
}

// ======================== Log-Mel kernel (shared by mfcc and whisperMelSpectrogram) ========================

template <typename T>
SD_KERNEL void logMelSpectrogramKernel(const T* input, T* melOut,
                                        sd::LongType batchSize, sd::LongType numSamples,
                                        int fftSize, int hopLength,
                                        int numMelBins, int numFreqBins,
                                        sd::LongType numFrames, int sampleRate,
                                        double lowerMel, double upperMel) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const sd::LongType total = batchSize * numMelBins * numFrames;
    if (idx >= total) return;

    const auto b = idx / (numMelBins * numFrames);
    const auto mf = idx % (numMelBins * numFrames);
    const auto m = mf / numFrames;
    const auto f = mf % numFrames;

    const sd::LongType frameStart = f * hopLength;

    double melStep = (upperMel - lowerMel) / (numMelBins + 1);
    double fLeft   = d_melToHz(lowerMel + m * melStep) * fftSize / sampleRate;
    double fCenter = d_melToHz(lowerMel + (m + 1) * melStep) * fftSize / sampleRate;
    double fRight  = d_melToHz(lowerMel + (m + 2) * melStep) * fftSize / sampleRate;

    T melSum = 0;
    for (int k = 0; k < numFreqBins; k++) {
        T sumReal = 0, sumImag = 0;
        for (int n = 0; n < fftSize; n++) {
            T hann = static_cast<T>(0.5 * (1.0 - cos(2.0 * M_PI * n / fftSize)));
            T val = input[b * numSamples + frameStart + n] * hann;
            double angle = -2.0 * M_PI * k * n / fftSize;
            sumReal += val * static_cast<T>(cos(angle));
            sumImag += val * static_cast<T>(sin(angle));
        }
        T power = sumReal * sumReal + sumImag * sumImag;  // power=2

        double freq = static_cast<double>(k);
        T weight = 0;
        if (freq >= fLeft && freq <= fCenter && fCenter > fLeft)
            weight = static_cast<T>((freq - fLeft) / (fCenter - fLeft));
        else if (freq > fCenter && freq <= fRight && fRight > fCenter)
            weight = static_cast<T>((fRight - freq) / (fRight - fCenter));

        melSum += weight * power;
    }

    T logMel = sd::math::sd_log<T, T>(sd::math::sd_max<T>(melSum, static_cast<T>(1e-10)));
    melOut[b * numMelBins * numFrames + m * numFrames + f] = logMel;
}

// ======================== MFCC ========================
// Two kernels: kernel 1 → log-mel temp buffer, kernel 2 → DCT-II

template <typename T>
SD_KERNEL void dctKernel(const T* logMel, T* mfccOut,
                          sd::LongType batchSize, int numMelBins, int numMfcc,
                          sd::LongType numFrames) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const sd::LongType total = batchSize * numMfcc * numFrames;
    if (idx >= total) return;

    const auto b = idx / (numMfcc * numFrames);
    const auto cf = idx % (numMfcc * numFrames);
    const auto c = cf / numFrames;
    const auto f = cf % numFrames;

    T sum = 0;
    for (int mm = 0; mm < numMelBins; mm++) {
        T lm = logMel[b * numMelBins * numFrames + mm * numFrames + f];
        sum += lm * static_cast<T>(cos(M_PI * c * (mm + 0.5) / numMelBins));
    }
    mfccOut[b * numMfcc * numFrames + c * numFrames + f] = sum;
}

template <typename T>
static void mfcc_(LaunchContext* context, NDArray* input,
                   int sampleRate, int fftSize, int hopLength,
                   int numMelBins, int numMfcc,
                   double lowerEdgeHz, double upperEdgeHz,
                   NDArray* output) {
    const auto inputRank = input->rankOf();
    const bool hasBatch = inputRank == 2;
    const auto batchSize = hasBatch ? input->sizeAt(0) : 1;
    const auto numSamples = hasBatch ? input->sizeAt(1) : input->sizeAt(0);
    const int numFreqBins = fftSize / 2 + 1;
    const auto numFrames = (numSamples - fftSize) / hopLength + 1;

    double lowerMel = 2595.0 * sd::math::sd_log10_raw(1.0 + lowerEdgeHz / 700.0);
    double upperMel = 2595.0 * sd::math::sd_log10_raw(1.0 + upperEdgeHz / 700.0);

    // Temp buffer for log-mel [batchSize, numMelBins, numFrames]
    std::vector<sd::LongType> melShape = {batchSize, numMelBins, numFrames};
    NDArray melTemp('c', melShape, input->dataType(), context);

    // Kernel 1: DFT + mel filterbank + log → melTemp
    // input is already prepared by the outer public wrapper; melTemp is a fresh device array.
    NDArray::prepareSpecialUse({&melTemp}, {input});

    const auto melTotal = batchSize * numMelBins * numFrames;
    dim3 launchDims = getLaunchDims("audio");
    int numBlocks = (melTotal + launchDims.y - 1) / launchDims.y;

    logMelSpectrogramKernel<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(input->specialBuffer()),
        reinterpret_cast<T*>(melTemp.specialBuffer()),
        batchSize, numSamples, fftSize, hopLength,
        numMelBins, numFreqBins, numFrames, sampleRate,
        lowerMel, upperMel);

    NDArray::registerSpecialUse({&melTemp}, {input});

    // Kernel 2: DCT-II → output
    NDArray::prepareSpecialUse({output}, {&melTemp});

    const auto mfccTotal = batchSize * numMfcc * numFrames;
    numBlocks = (mfccTotal + launchDims.y - 1) / launchDims.y;

    dctKernel<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(melTemp.specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        batchSize, numMelBins, numMfcc, numFrames);

    NDArray::registerSpecialUse({output}, {&melTemp});
}

void mfcc(LaunchContext* context, NDArray* input,
           int sampleRate, int fftSize, int hopLength,
           int numMelBins, int numMfcc,
           double lowerEdgeHz, double upperEdgeHz,
           NDArray* output) {
    // Note: inner mfcc_ manages per-kernel prepare/register for its temp buffer.
    // The outer prepare/register here covers the public NDArray tracking contract.
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    NDArray::prepareSpecialUse({out}, {in});
    BUILD_SINGLE_SELECTOR(in->dataType(), mfcc_,
                          (context, in, sampleRate, fftSize, hopLength, numMelBins, numMfcc,
                           lowerEdgeHz, upperEdgeHz, out),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({out}, {in});
    audioFinish(input, in, output, out);
}

// ======================== Griffin-Lim ========================
// griffinLim_ in helpers/cpu/audio.cpp is the contract: every kernel below computes one output element per thread with
// each fold serial in the CPU loop's own order and type, so no atomic and no reduction tree reorders a sum.
//   griffinTablesKernel        the T window, its squares, and the [n][k] inverse / [k][n] forward cos and sin of the
//                              angle T(((+-2 pi * k) * n) / fftSize) widened back to DOUBLE
//   griffinWindowSumKernel     wsum[s] = sum_f windowSq[s - f * hop] in T, ascending f
//   griffinFrameKernel         frame[b][f][n] = (window[n] * T(sum_k re * cos - im * sin)) * invFft, the sum in DOUBLE
//                              over ascending k, re = mag * cos(phase), im = mag * sin(phase) in DOUBLE
//   griffinOverlapAddKernel    signal[b][s] = the frames overlap-added in T in ascending f, divided by wsum[s] where it
//                              exceeds T(1e-8)
//   griffinPhaseKernel         phase[b][k][f] = T(atan2(sum_n v * sin, sum_n v * cos)), v = double(signal * window) with
//                              the product in T, both sums in DOUBLE over ascending n

// One thread per (n, column), columns = max(bins, 1): column 0 also writes the window, so a spectrum without bins
// still gets native's window (its frames are window * T(0) * invFft).
template <typename T>
SD_KERNEL void griffinTablesKernel(T* window, T* windowSq, double* invCos, double* invSin, double* fwdCos,
                                   double* fwdSin, int fftSize, sd::LongType numFreqBins, sd::LongType columns) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<sd::LongType>(fftSize) * columns) return;
    const sd::LongType n = idx / columns;
    const sd::LongType k = idx % columns;
    if (k == 0) {
        window[n] = static_cast<T>(0.5 * (1.0 - cos(2.0 * M_PI * n / fftSize)));
        windowSq[n] = window[n] * window[n];
    }
    if (k >= numFreqBins) return;
    const double anglePos = static_cast<double>(static_cast<T>(2.0 * M_PI * k * n / fftSize));
    invCos[n * numFreqBins + k] = cos(anglePos);
    invSin[n * numFreqBins + k] = sin(anglePos);
    const double angleNeg = static_cast<double>(static_cast<T>(-2.0 * M_PI * k * n / fftSize));
    fwdCos[k * fftSize + n] = cos(angleNeg);
    fwdSin[k * fftSize + n] = sin(angleNeg);
}

template <typename T>
SD_KERNEL void griffinWindowSumKernel(const T* windowSq, T* windowSum, sd::LongType numFrames,
                                      sd::LongType numSamples, int fftSize, int hopLength) {
    const sd::LongType s = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (s >= numSamples) return;
    T sum = static_cast<T>(0);
    for (sd::LongType f = 0; f < numFrames; ++f) {
        const sd::LongType n = s - f * hopLength;
        if (n >= 0 && n < fftSize) sum += windowSq[n];
    }
    windowSum[s] = sum;
}

template <typename T>
SD_KERNEL void griffinFrameKernel(const T* magnitude, const T* phase, const T* window, const double* invCos,
                                  const double* invSin, T* frames, sd::LongType batchSize,
                                  sd::LongType numFreqBins, sd::LongType numFrames, int fftSize) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= batchSize * numFrames * fftSize) return;
    const sd::LongType b = idx / (numFrames * fftSize);
    const sd::LongType f = (idx / fftSize) % numFrames;
    const sd::LongType n = idx % fftSize;
    const double* cRow = invCos + n * numFreqBins;
    const double* sRow = invSin + n * numFreqBins;
    double sum = 0.0;
    for (sd::LongType k = 0; k < numFreqBins; ++k) {
        const sd::LongType at = b * numFreqBins * numFrames + k * numFrames + f;
        const double mag = static_cast<double>(magnitude[at]);
        const double ph = static_cast<double>(phase[at]);
        const double re = mag * cos(ph);
        const double im = mag * sin(ph);
        sum += re * cRow[k] - im * sRow[k];
    }
    const T invFft = static_cast<T>(1) / static_cast<T>(fftSize);
    frames[idx] = window[n] * static_cast<T>(sum) * invFft;
}

template <typename T>
SD_KERNEL void griffinOverlapAddKernel(const T* frames, const T* windowSum, T* signal, sd::LongType batchSize,
                                       sd::LongType numFrames, sd::LongType numSamples, int fftSize, int hopLength) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= batchSize * numSamples) return;
    const sd::LongType b = idx / numSamples;
    const sd::LongType s = idx % numSamples;
    T sum = static_cast<T>(0);
    for (sd::LongType f = 0; f < numFrames; ++f) {
        const sd::LongType n = s - f * hopLength;
        if (n >= 0 && n < fftSize) sum += frames[(b * numFrames + f) * fftSize + n];
    }
    if (windowSum[s] > static_cast<T>(1e-8)) sum /= windowSum[s];
    signal[idx] = sum;
}

template <typename T>
SD_KERNEL void griffinPhaseKernel(const T* signal, const T* window, const double* fwdCos, const double* fwdSin,
                                  T* phase, sd::LongType batchSize, sd::LongType numFreqBins,
                                  sd::LongType numFrames, sd::LongType numSamples, int fftSize, int hopLength) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= batchSize * numFreqBins * numFrames) return;
    const sd::LongType b = idx / (numFreqBins * numFrames);
    const sd::LongType k = (idx / numFrames) % numFreqBins;
    const sd::LongType f = idx % numFrames;
    const T* frame = signal + b * numSamples + f * hopLength;
    const double* cRow = fwdCos + k * fftSize;
    const double* sRow = fwdSin + k * fftSize;
    double sumReal = 0.0;
    double sumImag = 0.0;
    for (int n = 0; n < fftSize; ++n) {
        const double v = static_cast<double>(frame[n] * window[n]);
        sumReal += v * cRow[n];
        sumImag += v * sRow[n];
    }
    phase[idx] = static_cast<T>(atan2(sumImag, sumReal));
}

template <typename T>
static void griffinLim_(LaunchContext* context, NDArray* magnitudeSpectrogram,
                         int fftSize, int hopLength, int numIterations,
                         NDArray* output) {
    const sd::LongType batchSize   = magnitudeSpectrogram->sizeAt(0);
    const sd::LongType numFreqBins = magnitudeSpectrogram->sizeAt(1);
    const sd::LongType numFrames   = magnitudeSpectrogram->sizeAt(2);
    const sd::LongType numSamples  = (numFrames - 1) * hopLength + fftSize;
    const sd::LongType columns = numFreqBins > 0 ? numFreqBins : 1;
    const sd::LongType tableLength = static_cast<sd::LongType>(fftSize) * columns;
    const sd::LongType frameLength = batchSize * numFrames * fftSize;
    const sd::LongType phaseLength = batchSize * numFreqBins * numFrames;
    const sd::LongType signalLength = batchSize * numSamples;
    if (signalLength <= 0) return;
    const DataType type = magnitudeSpectrogram->dataType();

    // NDArray('c', shape, dtype, context) binds the shape as a non-const reference.
    std::vector<sd::LongType> windowShape = {static_cast<sd::LongType>(fftSize)};
    std::vector<sd::LongType> windowSumShape = {numSamples};
    std::vector<sd::LongType> tableShape = {tableLength};
    std::vector<sd::LongType> framesShape = {frameLength};
    std::vector<sd::LongType> phaseShape = {phaseLength};
    std::vector<sd::LongType> signalShape = {batchSize, numSamples};
    NDArray window('c', windowShape, type, context);
    NDArray windowSq('c', windowShape, type, context);
    NDArray windowSum('c', windowSumShape, type, context);
    NDArray invCos('c', tableShape, DataType::DOUBLE, context);
    NDArray invSin('c', tableShape, DataType::DOUBLE, context);
    NDArray fwdCos('c', tableShape, DataType::DOUBLE, context);
    NDArray fwdSin('c', tableShape, DataType::DOUBLE, context);
    NDArray frames('c', framesShape, type, context);
    NDArray phase('c', phaseShape, type, context);
    NDArray signal('c', signalShape, type, context);

    const dim3 launchDims = getLaunchDims("audio");
    auto stream = context->getCudaStream();
    const auto blocksFor = [&](sd::LongType work) {
        return static_cast<unsigned int>((work + launchDims.y - 1) / launchDims.y);
    };

    NDArray::prepareSpecialUse({&window, &windowSq, &invCos, &invSin, &fwdCos, &fwdSin}, {});
    griffinTablesKernel<T><<<blocksFor(tableLength), launchDims.y, launchDims.z, *stream>>>(
        reinterpret_cast<T*>(window.specialBuffer()), reinterpret_cast<T*>(windowSq.specialBuffer()),
        reinterpret_cast<double*>(invCos.specialBuffer()), reinterpret_cast<double*>(invSin.specialBuffer()),
        reinterpret_cast<double*>(fwdCos.specialBuffer()), reinterpret_cast<double*>(fwdSin.specialBuffer()),
        fftSize, numFreqBins, columns);
    NDArray::registerSpecialUse({&window, &windowSq, &invCos, &invSin, &fwdCos, &fwdSin}, {});
    DebugHelper::checkErrorCode(stream, "griffin_lim: tables kernel failed");

    NDArray::prepareSpecialUse({&windowSum}, {&windowSq});
    griffinWindowSumKernel<T><<<blocksFor(numSamples), launchDims.y, launchDims.z, *stream>>>(
        reinterpret_cast<const T*>(windowSq.specialBuffer()), reinterpret_cast<T*>(windowSum.specialBuffer()),
        numFrames, numSamples, fftSize, hopLength);
    NDArray::registerSpecialUse({&windowSum}, {&windowSq});
    DebugHelper::checkErrorCode(stream, "griffin_lim: window sum kernel failed");

    // the phase estimate starts at 0
    phase.nullify();

    for (int iter = 0; iter < numIterations; iter++) {
        if (frameLength > 0) {
            NDArray::prepareSpecialUse({&frames}, {magnitudeSpectrogram, &phase, &window, &invCos, &invSin});
            griffinFrameKernel<T><<<blocksFor(frameLength), launchDims.y, launchDims.z, *stream>>>(
                reinterpret_cast<const T*>(magnitudeSpectrogram->specialBuffer()),
                reinterpret_cast<const T*>(phase.specialBuffer()), reinterpret_cast<const T*>(window.specialBuffer()),
                reinterpret_cast<const double*>(invCos.specialBuffer()),
                reinterpret_cast<const double*>(invSin.specialBuffer()), reinterpret_cast<T*>(frames.specialBuffer()),
                batchSize, numFreqBins, numFrames, fftSize);
            NDArray::registerSpecialUse({&frames}, {magnitudeSpectrogram, &phase, &window, &invCos, &invSin});
            DebugHelper::checkErrorCode(stream, "griffin_lim: frame kernel failed");
        }

        NDArray::prepareSpecialUse({&signal}, {&frames, &windowSum});
        griffinOverlapAddKernel<T><<<blocksFor(signalLength), launchDims.y, launchDims.z, *stream>>>(
            reinterpret_cast<const T*>(frames.specialBuffer()), reinterpret_cast<const T*>(windowSum.specialBuffer()),
            reinterpret_cast<T*>(signal.specialBuffer()), batchSize, numFrames, numSamples, fftSize, hopLength);
        NDArray::registerSpecialUse({&signal}, {&frames, &windowSum});
        DebugHelper::checkErrorCode(stream, "griffin_lim: overlap-add kernel failed");

        // native skips the last round's transform: the output is the signal
        if (iter < numIterations - 1 && phaseLength > 0) {
            NDArray::prepareSpecialUse({&phase}, {&signal, &window, &fwdCos, &fwdSin});
            griffinPhaseKernel<T><<<blocksFor(phaseLength), launchDims.y, launchDims.z, *stream>>>(
                reinterpret_cast<const T*>(signal.specialBuffer()), reinterpret_cast<const T*>(window.specialBuffer()),
                reinterpret_cast<const double*>(fwdCos.specialBuffer()),
                reinterpret_cast<const double*>(fwdSin.specialBuffer()), reinterpret_cast<T*>(phase.specialBuffer()),
                batchSize, numFreqBins, numFrames, numSamples, fftSize, hopLength);
            NDArray::registerSpecialUse({&phase}, {&signal, &window, &fwdCos, &fwdSin});
            DebugHelper::checkErrorCode(stream, "griffin_lim: phase kernel failed");
        }
    }

    output->assign(&signal);
}

void griffinLim(LaunchContext* context, NDArray* magnitudeSpectrogram,
                 int fftSize, int hopLength, int numIterations,
                 NDArray* output) {
    NDArray* in = audioDenseInput(magnitudeSpectrogram, magnitudeSpectrogram->dataType());
    NDArray* out = audioDenseOutput(output, magnitudeSpectrogram->dataType());
    NDArray::prepareSpecialUse({out}, {in});
    BUILD_SINGLE_SELECTOR(in->dataType(), griffinLim_,
                          (context, in, fftSize, hopLength, numIterations, out),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({out}, {in});
    audioFinish(magnitudeSpectrogram, in, output, out);
}

// ======================== Pitch Detection ========================
// One thread per (b, frame): autocorrelation over lag range

template <typename T>
SD_KERNEL void pitchDetectionKernel(const T* input, T* output,
                                     sd::LongType batchSize, sd::LongType numSamples,
                                     sd::LongType numFrames, int frameLength,
                                     int hopLength, int minLag, int maxLag,
                                     int sampleRate) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const sd::LongType total = batchSize * numFrames;
    if (idx >= total) return;

    const auto b = idx / numFrames;
    const auto f = idx % numFrames;
    const sd::LongType frameStart = f * hopLength;

    T maxCorr = 0;
    int bestLag = 0;

    for (int lag = minLag; lag <= maxLag && lag < frameLength; lag++) {
        T corr = 0, normA = 0, normB = 0;
        for (int n = 0; n < frameLength - lag; n++) {
            T a  = input[b * numSamples + frameStart + n];
            T bv = input[b * numSamples + frameStart + n + lag];
            corr  += a * bv;
            normA += a * a;
            normB += bv * bv;
        }
        T norm = sd::math::sd_sqrt<T, T>(normA * normB);
        // the guard is compared at double: T(1e-10) is not representable in every float storage type
        T normalizedCorr = (static_cast<double>(norm) > 1e-10) ? corr / norm : static_cast<T>(0);
        if (normalizedCorr > maxCorr) {
            maxCorr = normalizedCorr;
            bestLag = lag;
        }
    }

    output[idx] = (bestLag > 0 && maxCorr > static_cast<T>(0.2))
        ? static_cast<T>(sampleRate) / static_cast<T>(bestLag)
        : static_cast<T>(0);
}

template <typename T>
static void pitchDetection_(LaunchContext* context, NDArray* input,
                             int sampleRate, int frameLength, int hopLength,
                             double minFreq, double maxFreq,
                             NDArray* output) {
    const auto inputRank = input->rankOf();
    const bool hasBatch = inputRank == 2;
    const auto batchSize = hasBatch ? input->sizeAt(0) : 1;
    const auto numSamples = hasBatch ? input->sizeAt(1) : input->sizeAt(0);
    const auto numFrames = (numSamples - frameLength) / hopLength + 1;

    // lags at or beyond frameLength are never visited (lag < frameLength), so the quotients are clamped there before the
    // int conversion, which is undefined for a value outside int's range (a tiny minFreq or maxFreq)
    const double lagLimit = static_cast<double>(frameLength);
    const double minLagD = static_cast<double>(sampleRate) / maxFreq;
    const double maxLagD = static_cast<double>(sampleRate) / minFreq;
    const int minLag = static_cast<int>(minLagD < lagLimit ? minLagD : lagLimit);
    const int maxLag = static_cast<int>(maxLagD < lagLimit ? maxLagD : lagLimit);

    const auto total = batchSize * numFrames;
    dim3 launchDims = getLaunchDims("audio");
    const int numBlocks = (total + launchDims.y - 1) / launchDims.y;

    pitchDetectionKernel<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(input->specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        batchSize, numSamples, numFrames, frameLength, hopLength,
        minLag, maxLag, sampleRate);
}

void pitchDetection(LaunchContext* context, NDArray* input,
                     int sampleRate, int frameLength, int hopLength,
                     double minFreq, double maxFreq,
                     NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    NDArray::prepareSpecialUse({out}, {in});
    BUILD_SINGLE_SELECTOR(in->dataType(), pitchDetection_,
                          (context, in, sampleRate, frameLength, hopLength, minFreq, maxFreq, out),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({out}, {in});
    audioFinish(input, in, output, out);
}

// ======================== Audio Resample ========================
// One thread per (b, output_sample): sinc interpolation with Blackman-like window

template <typename T>
SD_KERNEL void resampleKernel(const T* input, T* output,
                               sd::LongType batchSize,
                               sd::LongType origSamples, sd::LongType targetSamples,
                               double ratio, int sincRadius) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const sd::LongType total = batchSize * targetSamples;
    if (idx >= total) return;

    const auto b = idx / targetSamples;
    const auto i = idx % targetSamples;

    double srcPos = i * ratio;
    int srcCenter = static_cast<int>(srcPos);
    double sum       = 0;
    double weightSum = 0;

    for (int j = srcCenter - sincRadius + 1; j <= srcCenter + sincRadius; j++) {
        if (j >= 0 && j < origSamples) {
            double x = srcPos - j;
            double weight;
            if (x < 1e-10 && x > -1e-10) {
                weight = 1.0;
            } else if (x < sincRadius && x > -sincRadius) {
                double pix     = M_PI * x;
                double pixOverA = M_PI * x / sincRadius;
                weight = (sin(pix) / pix) * (sin(pixOverA) / pixOverA);
            } else {
                weight = 0.0;
            }
            sum       += static_cast<double>(input[b * origSamples + j]) * weight;
            weightSum += weight;
        }
    }

    output[idx] = (weightSum > 1e-10)
        ? static_cast<T>(sum / weightSum)
        : static_cast<T>(0);
}

template <typename T>
static void audioResample_(LaunchContext* context, NDArray* input,
                            int origSampleRate, int targetSampleRate,
                            NDArray* output) {
    const auto inputRank = input->rankOf();
    const bool hasBatch = inputRank == 2;
    const auto batchSize    = hasBatch ? input->sizeAt(0)  : 1;
    const auto origSamples  = hasBatch ? input->sizeAt(1)  : input->sizeAt(0);
    const auto targetSamples = hasBatch ? output->sizeAt(1) : output->sizeAt(0);

    const double ratio = static_cast<double>(origSampleRate) / static_cast<double>(targetSampleRate);
    const int sincRadius = 8;

    const auto total = batchSize * targetSamples;
    dim3 launchDims = getLaunchDims("audio");
    const int numBlocks = (total + launchDims.y - 1) / launchDims.y;

    resampleKernel<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(input->specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        batchSize, origSamples, targetSamples, ratio, sincRadius);
}

void audioResample(LaunchContext* context, NDArray* input,
                    int origSampleRate, int targetSampleRate,
                    NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    NDArray::prepareSpecialUse({out}, {in});
    BUILD_SINGLE_SELECTOR(in->dataType(), audioResample_,
                          (context, in, origSampleRate, targetSampleRate, out),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({out}, {in});
    audioFinish(input, in, output, out);
}

// ======================== Whisper Mel Spectrogram ========================
// Two kernels:
//   Kernel 1: compute mel spectrogram (power=2) with pad/trim to targetFrames → device temp
//             (reuses melSpectrogramKernelFull; we write directly into output and zero padding)
//   Kernel 2: per-batch log10 normalization (global-max reduction → clamp → scale)

// Kernel: apply log10(max(x,1e-10)) in-place
template <typename T>
SD_KERNEL void log10InPlaceKernel(T* buf, sd::LongType n) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    T v = buf[idx];
    // whisperMelSpectrogram_'s own test (helpers/cpu/audio.cpp): a NaN takes the floor, as every value not above it
    // does, so no NaN reaches the batch max.
    v = v > static_cast<T>(1e-10) ? v : static_cast<T>(1e-10);
    buf[idx] = static_cast<T>(sd::math::sd_log10_raw(static_cast<double>(v)));
}

// Kernel: per-batch global-max reduction (one block per batch element, shared mem)
template <typename T>
SD_KERNEL void batchMaxKernel(const T* buf, T* batchMax,
                               sd::LongType batchSize, sd::LongType elemsPerBatch) {
    extern __shared__ char shmem[];
    T* shMax = reinterpret_cast<T*>(shmem);

    const auto b = blockIdx.x;
    if (b >= batchSize) return;

    const T* bPtr = buf + b * elemsPerBatch;
    T localMax = static_cast<T>(-1e30);
    for (sd::LongType i = threadIdx.x; i < elemsPerBatch; i += blockDim.x) {
        T v = bPtr[i];
        if (v > localMax) localMax = v;
    }
    shMax[threadIdx.x] = localMax;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (shMax[threadIdx.x + stride] > shMax[threadIdx.x])
                shMax[threadIdx.x] = shMax[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) batchMax[b] = shMax[0];
}

// Kernel: clamp to (globalMax - 8) then (x+4)/4 in-place
template <typename T>
SD_KERNEL void whisperNormalizeKernel(T* buf, const T* batchMax,
                                       sd::LongType batchSize, sd::LongType elemsPerBatch) {
    const sd::LongType idx = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const sd::LongType total = batchSize * elemsPerBatch;
    if (idx >= total) return;

    const auto b = idx / elemsPerBatch;
    T clampMin = batchMax[b] - static_cast<T>(8.0);
    T v = buf[idx];
    if (v < clampMin) v = clampMin;
    buf[idx] = (v + static_cast<T>(4.0)) / static_cast<T>(4.0);
}

template <typename T>
static void whisperMelSpectrogram_(LaunchContext* context, NDArray* input,
                                    int sampleRate, int fftSize, int hopLength,
                                    int numMelBins, int targetFrames,
                                    double lowerEdgeHz, double upperEdgeHz,
                                    NDArray* output) {
    const auto inputRank = input->rankOf();
    const bool hasBatch = inputRank == 2;
    const auto batchSize = hasBatch ? input->sizeAt(0) : 1;
    const auto numSamples = hasBatch ? input->sizeAt(1) : input->sizeAt(0);
    const int numFreqBins = fftSize / 2 + 1;
    const auto rawNumFrames = (numSamples - fftSize) / hopLength + 1;

    double lowerMel = 2595.0 * sd::math::sd_log10_raw(1.0 + lowerEdgeHz / 700.0);
    double upperMel = 2595.0 * sd::math::sd_log10_raw(1.0 + upperEdgeHz / 700.0);

    dim3 launchDims = getLaunchDims("audio");

    // Kernel 1: compute mel spectrogram (power=2) into a temp buffer [batchSize, numMelBins, rawNumFrames],
    // then D2D copy with pad/trim into output [batchSize, numMelBins, targetFrames].
    {
        const auto rawTotal = batchSize * numMelBins * rawNumFrames;
        int numBlocks = (rawTotal + launchDims.y - 1) / launchDims.y;

        std::vector<sd::LongType> tmpShape = {batchSize, numMelBins, rawNumFrames};
        NDArray tmpMel('c', tmpShape, input->dataType(), context);
        NDArray::prepareSpecialUse({&tmpMel}, {input});

        melSpectrogramKernelFull<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
            reinterpret_cast<const T*>(input->specialBuffer()),
            reinterpret_cast<T*>(tmpMel.specialBuffer()),
            batchSize, numSamples, fftSize, hopLength,
            numMelBins, numFreqBins, rawNumFrames, sampleRate,
            lowerMel, upperMel, 2.0);
        NDArray::registerSpecialUse({&tmpMel}, {input});

        // Pad/trim: copy each (b, m) stripe D2D on the launch stream through the pool readiness
        // contract (both tmpMel and output are pool-backed specials). tmpMel's free at scope exit is
        // ordered after these copies by DataBuffer::prepareSpecialFree, so no host sync is needed.
        NDArray::prepareSpecialUse({output}, {&tmpMel});
        cudaStream_t padStream = *context->getCudaStream();
        const sd::LongType framesToCopy = (rawNumFrames < targetFrames) ? rawNumFrames : targetFrames;
        const size_t elemSz = sizeof(T);
        T* tmpPtr = reinterpret_cast<T*>(tmpMel.specialBuffer());
        T* outPtr = reinterpret_cast<T*>(output->specialBuffer());
        for (sd::LongType b = 0; b < batchSize; b++) {
            for (int m = 0; m < numMelBins; m++) {
                T* src = tmpPtr + b * numMelBins * rawNumFrames + m * rawNumFrames;
                T* dst = outPtr + b * numMelBins * targetFrames + m * targetFrames;
                cudaError_t copyStatus = sd::memory::CudaMemoryPool::memcpyAsync(
                    dst, src, framesToCopy * elemSz, cudaMemcpyDeviceToDevice, padStream);
                if (copyStatus == cudaSuccess && framesToCopy < targetFrames)
                    copyStatus = sd::memory::CudaMemoryPool::memsetAsync(
                        dst + framesToCopy, 0, (targetFrames - framesToCopy) * elemSz, padStream);
                if (copyStatus != cudaSuccess) {
                    std::string error = "whisperMelSpectrogram: pad/trim stripe copy failed: ";
                    error += cudaGetErrorString(copyStatus);
                    THROW_EXCEPTION(error.c_str());
                }
            }
        }
        NDArray::registerSpecialUse({output}, {&tmpMel});
    }

    // Kernel 2: log10 in-place on output
    {
        const sd::LongType outTotal = batchSize * numMelBins * targetFrames;
        int numBlocks = (outTotal + launchDims.y - 1) / launchDims.y;
        NDArray::prepareSpecialUse({output}, {});
        log10InPlaceKernel<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
            reinterpret_cast<T*>(output->specialBuffer()), outTotal);
        NDArray::registerSpecialUse({output}, {});
    }

    // Kernel 3: per-batch global max reduction
    const sd::LongType elemsPerBatch = numMelBins * targetFrames;
    std::vector<sd::LongType> maxShape = {batchSize};
    NDArray batchMaxArr('c', maxShape, input->dataType(), context);
    {
        NDArray::prepareSpecialUse({&batchMaxArr}, {output});
        int sharedSz = launchDims.y * sizeof(T);
        // grid = batchSize (one block per batch element, data-driven), block+shmem from launchDims
        batchMaxKernel<T><<<batchSize, launchDims.y, sharedSz, *context->getCudaStream()>>>(
            reinterpret_cast<const T*>(output->specialBuffer()),
            reinterpret_cast<T*>(batchMaxArr.specialBuffer()),
            batchSize, elemsPerBatch);
        NDArray::registerSpecialUse({&batchMaxArr}, {output});
    }

    // Kernel 4: clamp + scale in-place
    {
        const sd::LongType outTotal = batchSize * elemsPerBatch;
        int numBlocks = (outTotal + launchDims.y - 1) / launchDims.y;
        NDArray::prepareSpecialUse({output}, {&batchMaxArr});
        whisperNormalizeKernel<T><<<numBlocks, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
            reinterpret_cast<T*>(output->specialBuffer()),
            reinterpret_cast<const T*>(batchMaxArr.specialBuffer()),
            batchSize, elemsPerBatch);
        NDArray::registerSpecialUse({output}, {&batchMaxArr});
    }
}

void whisperMelSpectrogram(LaunchContext* context, NDArray* input,
                            int sampleRate, int fftSize, int hopLength,
                            int numMelBins, int targetFrames,
                            double lowerEdgeHz, double upperEdgeHz,
                            NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    NDArray::prepareSpecialUse({out}, {in});
    BUILD_SINGLE_SELECTOR(in->dataType(), whisperMelSpectrogram_,
                          (context, in, sampleRate, fftSize, hopLength,
                           numMelBins, targetFrames, lowerEdgeHz, upperEdgeHz, out),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({out}, {in});
    audioFinish(input, in, output, out);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
