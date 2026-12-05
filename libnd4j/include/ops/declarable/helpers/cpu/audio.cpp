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

#include <execution/Threads.h>
#include <ops/declarable/helpers/audio.h>
#include <math/templatemath.h>
#include <cmath>
#include <algorithm>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sd {
namespace ops {
namespace helpers {

// Convert frequency in Hz to mel scale
static double hzToMel(double hz) {
    return 2595.0 * sd::math::sd_log10_raw(1.0 + hz / 700.0);
}

// Convert mel scale to frequency in Hz
static double melToHz(double mel) {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

// The loops below address every operand through one flat index (b * numSamples + i, k * numFrames + f, ...), which is
// right only for a dense C-order buffer of the loop's own float type T. An operand that is a strided view, F-ordered or of
// another float type is repacked into such a buffer first (an input), or produced in one and then assigned into the real
// array (an output). aWeighting_ is the stride-aware pattern and needs none of this.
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

template <typename T>
static void melFilterbank_(LaunchContext* context, int numMelBins, int fftSize,
                            int sampleRate, double lowerEdgeHz, double upperEdgeHz,
                            NDArray* output) {
    auto outputPtr = output->bufferAsT<T>();
    const int numFreqBins = fftSize / 2 + 1;

    double lowerMel = hzToMel(lowerEdgeHz);
    double upperMel = hzToMel(upperEdgeHz);

    // Create evenly spaced mel points
    std::vector<double> melPoints(numMelBins + 2);
    for (int i = 0; i < numMelBins + 2; i++) {
        melPoints[i] = lowerMel + (upperMel - lowerMel) * i / (numMelBins + 1);
    }

    // Convert mel points to Hz then to FFT bin indices
    std::vector<double> hzPoints(numMelBins + 2);
    std::vector<double> binPoints(numMelBins + 2);
    for (int i = 0; i < numMelBins + 2; i++) {
        hzPoints[i] = melToHz(melPoints[i]);
        binPoints[i] = hzPoints[i] * fftSize / sampleRate;
    }

    auto func = PRAGMA_THREADS_FOR {
        for (auto m = start; m < stop; m++) {
            double fLeft = binPoints[m];
            double fCenter = binPoints[m + 1];
            double fRight = binPoints[m + 2];

            for (int k = 0; k < numFreqBins; k++) {
                double freq = static_cast<double>(k);
                T val = 0;

                if (freq >= fLeft && freq <= fCenter && fCenter > fLeft) {
                    val = static_cast<T>((freq - fLeft) / (fCenter - fLeft));
                } else if (freq > fCenter && freq <= fRight && fRight > fCenter) {
                    val = static_cast<T>((fRight - freq) / (fRight - fCenter));
                }

                outputPtr[m * numFreqBins + k] = val;
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, numMelBins, 1);
}

void melFilterbank(LaunchContext* context, int numMelBins, int fftSize,
                    int sampleRate, double lowerEdgeHz, double upperEdgeHz,
                    NDArray* output) {
    NDArray* out = audioDenseOutput(output, output->dataType());
    BUILD_SINGLE_SELECTOR(out->dataType(), melFilterbank_,
                          (context, numMelBins, fftSize, sampleRate, lowerEdgeHz, upperEdgeHz, out),
                          SD_FLOAT_TYPES);
    audioFinish(nullptr, nullptr, output, out);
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

    auto inputPtr = input->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();

    // Build mel filterbank
    std::vector<T> melFb(numMelBins * numFreqBins, 0);
    {
        double lowerMel = hzToMel(lowerEdgeHz);
        double upperMel = hzToMel(upperEdgeHz);
        std::vector<double> melPoints(numMelBins + 2);
        for (int i = 0; i < numMelBins + 2; i++)
            melPoints[i] = lowerMel + (upperMel - lowerMel) * i / (numMelBins + 1);
        std::vector<double> binPoints(numMelBins + 2);
        for (int i = 0; i < numMelBins + 2; i++)
            binPoints[i] = melToHz(melPoints[i]) * fftSize / sampleRate;

        for (int m = 0; m < numMelBins; m++) {
            double fLeft = binPoints[m], fCenter = binPoints[m + 1], fRight = binPoints[m + 2];
            for (int k = 0; k < numFreqBins; k++) {
                double freq = static_cast<double>(k);
                if (freq >= fLeft && freq <= fCenter && fCenter > fLeft)
                    melFb[m * numFreqBins + k] = static_cast<T>((freq - fLeft) / (fCenter - fLeft));
                else if (freq > fCenter && freq <= fRight && fRight > fCenter)
                    melFb[m * numFreqBins + k] = static_cast<T>((fRight - freq) / (fRight - fCenter));
            }
        }
    }

    // Hann window
    std::vector<T> window(fftSize);
    for (int i = 0; i < fftSize; i++)
        window[i] = static_cast<T>(0.5 * (1.0 - std::cos(2.0 * M_PI * i / fftSize)));

    auto func = PRAGMA_THREADS_FOR_2D {
        std::vector<T> frame(fftSize);
        std::vector<T> powerSpec(numFreqBins);

        for (auto b = start_x; b < stop_x; b++) {
            for (auto f = start_y; f < stop_y; f++) {
                sd::LongType frameStart = f * hopLength;

                // Extract windowed frame
                for (int i = 0; i < fftSize; i++) {
                    T val = inputPtr[b * numSamples + frameStart + i];
                    frame[i] = val * window[i];
                }

                // Compute power spectrum via DFT
                for (int k = 0; k < numFreqBins; k++) {
                    T sumReal = 0, sumImag = 0;
                    for (int n = 0; n < fftSize; n++) {
                        T angle = static_cast<T>(-2.0 * M_PI * k * n / fftSize);
                        sumReal += frame[n] * sd::math::sd_cos<T, T>(angle);
                        sumImag += frame[n] * sd::math::sd_sin<T, T>(angle);
                    }
                    T mag = sd::math::sd_sqrt<T, T>(sumReal * sumReal + sumImag * sumImag);
                    powerSpec[k] = (power == 2.0) ? mag * mag : static_cast<T>(sd::math::sd_pow<T,T,T>(mag, static_cast<T>(power)));
                }

                // Apply mel filterbank
                for (int m = 0; m < numMelBins; m++) {
                    T sum = 0;
                    for (int k = 0; k < numFreqBins; k++) {
                        sum += melFb[m * numFreqBins + k] * powerSpec[k];
                    }
                    outputPtr[b * numMelBins * numFrames + m * numFrames + f] = sum;
                }
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1, 0, numFrames, 1);
}

void melSpectrogram(LaunchContext* context, NDArray* input,
                     int sampleRate, int fftSize, int hopLength, int numMelBins,
                     double lowerEdgeHz, double upperEdgeHz, double power,
                     NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    BUILD_SINGLE_SELECTOR(in->dataType(), melSpectrogram_,
                          (context, in, sampleRate, fftSize, hopLength, numMelBins,
                           lowerEdgeHz, upperEdgeHz, power, out),
                          SD_FLOAT_TYPES);
    audioFinish(input, in, output, out);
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

    auto inputPtr = input->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();

    // Build mel filterbank
    std::vector<T> melFb(numMelBins * numFreqBins, 0);
    {
        double lowerMel = hzToMel(lowerEdgeHz);
        double upperMel = hzToMel(upperEdgeHz);
        std::vector<double> melPoints(numMelBins + 2);
        for (int i = 0; i < numMelBins + 2; i++)
            melPoints[i] = lowerMel + (upperMel - lowerMel) * i / (numMelBins + 1);
        std::vector<double> binPoints(numMelBins + 2);
        for (int i = 0; i < numMelBins + 2; i++)
            binPoints[i] = melToHz(melPoints[i]) * fftSize / sampleRate;

        for (int m = 0; m < numMelBins; m++) {
            double fLeft = binPoints[m], fCenter = binPoints[m + 1], fRight = binPoints[m + 2];
            for (int k = 0; k < numFreqBins; k++) {
                double freq = static_cast<double>(k);
                if (freq >= fLeft && freq <= fCenter && fCenter > fLeft)
                    melFb[m * numFreqBins + k] = static_cast<T>((freq - fLeft) / (fCenter - fLeft));
                else if (freq > fCenter && freq <= fRight && fRight > fCenter)
                    melFb[m * numFreqBins + k] = static_cast<T>((fRight - freq) / (fRight - fCenter));
            }
        }
    }

    // Hann window
    std::vector<T> window(fftSize);
    for (int i = 0; i < fftSize; i++)
        window[i] = static_cast<T>(0.5 * (1.0 - std::cos(2.0 * M_PI * i / fftSize)));

    auto func = PRAGMA_THREADS_FOR_2D {
        std::vector<T> frame(fftSize);
        std::vector<T> powerSpec(numFreqBins);
        std::vector<T> melEnergies(numMelBins);

        for (auto b = start_x; b < stop_x; b++) {
            for (auto f = start_y; f < stop_y; f++) {
                sd::LongType frameStart = f * hopLength;

                // Extract windowed frame
                for (int i = 0; i < fftSize; i++) {
                    T val = inputPtr[b * numSamples + frameStart + i];
                    frame[i] = val * window[i];
                }

                // Compute power spectrum
                for (int k = 0; k < numFreqBins; k++) {
                    T sumReal = 0, sumImag = 0;
                    for (int n = 0; n < fftSize; n++) {
                        T angle = static_cast<T>(-2.0 * M_PI * k * n / fftSize);
                        sumReal += frame[n] * sd::math::sd_cos<T, T>(angle);
                        sumImag += frame[n] * sd::math::sd_sin<T, T>(angle);
                    }
                    powerSpec[k] = sumReal * sumReal + sumImag * sumImag;
                }

                // Apply mel filterbank + log
                for (int m = 0; m < numMelBins; m++) {
                    T sum = 0;
                    for (int k = 0; k < numFreqBins; k++) {
                        sum += melFb[m * numFreqBins + k] * powerSpec[k];
                    }
                    melEnergies[m] = sd::math::sd_log<T, T>(sd::math::sd_max<T>(sum, static_cast<T>(1e-10)));
                }

                // DCT-II to get MFCCs
                for (int c = 0; c < numMfcc; c++) {
                    T sum = 0;
                    for (int m = 0; m < numMelBins; m++) {
                        sum += melEnergies[m] * std::cos(M_PI * c * (m + 0.5) / numMelBins);
                    }
                    outputPtr[b * numMfcc * numFrames + c * numFrames + f] = sum;
                }
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1, 0, numFrames, 1);
}

void mfcc(LaunchContext* context, NDArray* input,
           int sampleRate, int fftSize, int hopLength,
           int numMelBins, int numMfcc,
           double lowerEdgeHz, double upperEdgeHz,
           NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    BUILD_SINGLE_SELECTOR(in->dataType(), mfcc_,
                          (context, in, sampleRate, fftSize, hopLength, numMelBins, numMfcc,
                           lowerEdgeHz, upperEdgeHz, out),
                          SD_FLOAT_TYPES);
    audioFinish(input, in, output, out);
}

template <typename T>
static void griffinLim_(LaunchContext* context, NDArray* magnitudeSpectrogram,
                         int fftSize, int hopLength, int numIterations,
                         NDArray* output) {
    const auto batchSize = magnitudeSpectrogram->sizeAt(0);
    const auto numFreqBins = magnitudeSpectrogram->sizeAt(1);
    const auto numFrames = magnitudeSpectrogram->sizeAt(2);
    const auto numSamples = (numFrames - 1) * hopLength + fftSize;

    auto magPtr = magnitudeSpectrogram->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();

    // Hann window
    std::vector<T> window(fftSize);
    for (int i = 0; i < fftSize; i++)
        window[i] = static_cast<T>(0.5 * (1.0 - std::cos(2.0 * M_PI * i / fftSize)));

    for (sd::LongType b = 0; b < batchSize; b++) {
        // Initialize with random phase (use magnitude as initial estimate)
        std::vector<T> phase(numFreqBins * numFrames, 0);
        std::vector<T> signal(numSamples, 0);
        std::vector<T> windowSum(numSamples, 0);

        for (int iter = 0; iter < numIterations; iter++) {
            // ISTFT: reconstruct signal from magnitude + estimated phase
            std::fill(signal.begin(), signal.end(), static_cast<T>(0));
            std::fill(windowSum.begin(), windowSum.end(), static_cast<T>(0));

            for (sd::LongType f = 0; f < numFrames; f++) {
                sd::LongType frameStart = f * hopLength;

                // Inverse DFT for this frame
                for (int n = 0; n < fftSize; n++) {
                    T sum = 0;
                    for (int k = 0; k < numFreqBins; k++) {
                        T mag = magPtr[b * numFreqBins * numFrames + k * numFrames + f];
                        T ph = phase[k * numFrames + f];
                        T angle = static_cast<T>(2.0 * M_PI * k * n / fftSize);
                        sum += mag * std::cos(angle + ph);
                    }
                    signal[frameStart + n] += window[n] * sum / fftSize;
                    windowSum[frameStart + n] += window[n] * window[n];
                }
            }

            // Normalize by window sum
            for (sd::LongType i = 0; i < numSamples; i++) {
                if (windowSum[i] > static_cast<T>(1e-8))
                    signal[i] /= windowSum[i];
            }

            // STFT: compute phase from current signal estimate
            if (iter < numIterations - 1) {
                for (sd::LongType f = 0; f < numFrames; f++) {
                    sd::LongType frameStart = f * hopLength;
                    for (int k = 0; k < numFreqBins; k++) {
                        T sumReal = 0, sumImag = 0;
                        for (int n = 0; n < fftSize; n++) {
                            T val = signal[frameStart + n] * window[n];
                            T angle = static_cast<T>(-2.0 * M_PI * k * n / fftSize);
                            sumReal += val * std::cos(angle);
                            sumImag += val * std::sin(angle);
                        }
                        phase[k * numFrames + f] = std::atan2(sumImag, sumReal);
                    }
                }
            }
        }

        // Copy to output
        for (sd::LongType i = 0; i < numSamples; i++) {
            outputPtr[b * numSamples + i] = signal[i];
        }
    }
}

void griffinLim(LaunchContext* context, NDArray* magnitudeSpectrogram,
                 int fftSize, int hopLength, int numIterations,
                 NDArray* output) {
    NDArray* in = audioDenseInput(magnitudeSpectrogram, magnitudeSpectrogram->dataType());
    NDArray* out = audioDenseOutput(output, magnitudeSpectrogram->dataType());
    BUILD_SINGLE_SELECTOR(in->dataType(), griffinLim_,
                          (context, in, fftSize, hopLength, numIterations, out),
                          SD_FLOAT_TYPES);
    audioFinish(magnitudeSpectrogram, in, output, out);
}

template <typename T>
static void spectralCentroid_(LaunchContext* context, NDArray* input,
                               int sampleRate, int fftSize,
                               NDArray* output) {
    const auto batchSize = input->sizeAt(0);
    const auto numFreqBins = input->sizeAt(1);
    const auto numFrames = input->sizeAt(2);
    const T freqScale = static_cast<T>(sampleRate) / static_cast<T>(fftSize);

    auto inputPtr = input->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();

    auto func = PRAGMA_THREADS_FOR_2D {
        for (auto b = start_x; b < stop_x; b++) {
            for (auto f = start_y; f < stop_y; f++) {
                T weightedSum = 0;
                T magnitudeSum = 0;

                for (sd::LongType k = 0; k < numFreqBins; k++) {
                    T mag = inputPtr[b * numFreqBins * numFrames + k * numFrames + f];
                    T freq = static_cast<T>(k) * freqScale;
                    weightedSum += freq * mag;
                    magnitudeSum += mag;
                }

                // the guard is compared at double: T(1e-10) is not representable in every float storage type
                outputPtr[b * numFrames + f] = (static_cast<double>(magnitudeSum) > 1e-10)
                    ? weightedSum / magnitudeSum : static_cast<T>(0);
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1, 0, numFrames, 1);
}

void spectralCentroid(LaunchContext* context, NDArray* input,
                       int sampleRate, int fftSize,
                       NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    BUILD_SINGLE_SELECTOR(in->dataType(), spectralCentroid_,
                          (context, in, sampleRate, fftSize, out),
                          SD_FLOAT_TYPES);
    audioFinish(input, in, output, out);
}

template <typename T>
static void spectralRolloff_(LaunchContext* context, NDArray* input,
                              int sampleRate, int fftSize, double rolloffPercent,
                              NDArray* output) {
    const auto batchSize = input->sizeAt(0);
    const auto numFreqBins = input->sizeAt(1);
    const auto numFrames = input->sizeAt(2);
    const T freqScale = static_cast<T>(sampleRate) / static_cast<T>(fftSize);
    const T threshold = static_cast<T>(rolloffPercent);

    auto inputPtr = input->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();

    auto func = PRAGMA_THREADS_FOR_2D {
        for (auto b = start_x; b < stop_x; b++) {
            for (auto f = start_y; f < stop_y; f++) {
                T totalEnergy = 0;
                for (sd::LongType k = 0; k < numFreqBins; k++) {
                    totalEnergy += inputPtr[b * numFreqBins * numFrames + k * numFrames + f];
                }

                T cumulativeEnergy = 0;
                T rolloffFreq = 0;
                for (sd::LongType k = 0; k < numFreqBins; k++) {
                    cumulativeEnergy += inputPtr[b * numFreqBins * numFrames + k * numFrames + f];
                    if (cumulativeEnergy >= threshold * totalEnergy) {
                        rolloffFreq = static_cast<T>(k) * freqScale;
                        break;
                    }
                }

                outputPtr[b * numFrames + f] = rolloffFreq;
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1, 0, numFrames, 1);
}

void spectralRolloff(LaunchContext* context, NDArray* input,
                      int sampleRate, int fftSize, double rolloffPercent,
                      NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    BUILD_SINGLE_SELECTOR(in->dataType(), spectralRolloff_,
                          (context, in, sampleRate, fftSize, rolloffPercent, out),
                          SD_FLOAT_TYPES);
    audioFinish(input, in, output, out);
}

template <typename T>
static void chromaFeatures_(LaunchContext* context, NDArray* input,
                             int sampleRate, int fftSize, int numChroma,
                             NDArray* output) {
    const auto batchSize = input->sizeAt(0);
    const auto numFreqBins = input->sizeAt(1);
    const auto numFrames = input->sizeAt(2);

    auto inputPtr = input->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();

    // Precompute frequency-to-chroma mapping
    std::vector<int> chromaMap(numFreqBins);
    for (int k = 0; k < numFreqBins; k++) {
        double freqHz = static_cast<double>(k) * sampleRate / fftSize;
        if (freqHz > 0) {
            // Map frequency to chroma bin: numChroma * log2(freq/refFreq) mod numChroma (the octave is split into
            // numChroma bins; 12 gives the semitone bins)
            // Using A440 as reference: C4 = 261.63 Hz
            double semitone = static_cast<double>(numChroma) * sd::math::sd_log2_raw(freqHz / 261.63);
            int chromaBin = sd::sd_cast<double, int>(
                std::fmod(semitone + 100.0 * numChroma, static_cast<double>(numChroma)));
            if (chromaBin < 0) chromaBin += numChroma;
            chromaMap[k] = chromaBin % numChroma;
        } else {
            chromaMap[k] = 0;
        }
    }

    auto func = PRAGMA_THREADS_FOR_2D {
        for (auto b = start_x; b < stop_x; b++) {
            for (auto f = start_y; f < stop_y; f++) {
                // Zero output
                for (int c = 0; c < numChroma; c++) {
                    outputPtr[b * numChroma * numFrames + c * numFrames + f] = 0;
                }

                // Accumulate magnitudes into chroma bins
                for (sd::LongType k = 1; k < numFreqBins; k++) {
                    T mag = inputPtr[b * numFreqBins * numFrames + k * numFrames + f];
                    int c = chromaMap[k];
                    outputPtr[b * numChroma * numFrames + c * numFrames + f] += mag;
                }
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1, 0, numFrames, 1);
}

void chromaFeatures(LaunchContext* context, NDArray* input,
                     int sampleRate, int fftSize, int numChroma,
                     NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    BUILD_SINGLE_SELECTOR(in->dataType(), chromaFeatures_,
                          (context, in, sampleRate, fftSize, numChroma, out),
                          SD_FLOAT_TYPES);
    audioFinish(input, in, output, out);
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

    auto inputPtr = input->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();

    auto func = PRAGMA_THREADS_FOR_2D {
        for (auto b = start_x; b < stop_x; b++) {
            for (auto f = start_y; f < stop_y; f++) {
                sd::LongType frameStart = f * hopLength;
                int crossings = 0;

                for (int i = 1; i < frameLength; i++) {
                    T curr = inputPtr[b * numSamples + frameStart + i];
                    T prev = inputPtr[b * numSamples + frameStart + i - 1];
                    if ((curr >= 0 && prev < 0) || (curr < 0 && prev >= 0)) {
                        crossings++;
                    }
                }

                outputPtr[b * numFrames + f] = static_cast<T>(crossings) / static_cast<T>(frameLength - 1);
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1, 0, numFrames, 1);
}

void zeroCrossingRate(LaunchContext* context, NDArray* input,
                       int frameLength, int hopLength,
                       NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    BUILD_SINGLE_SELECTOR(in->dataType(), zeroCrossingRate_,
                          (context, in, frameLength, hopLength, out),
                          SD_FLOAT_TYPES);
    audioFinish(input, in, output, out);
}

template <typename T>
static void preEmphasis_(LaunchContext* context, NDArray* input,
                          double coefficient, NDArray* output) {
    const auto length = input->lengthOf();
    auto inputPtr = input->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();
    const T coeff = static_cast<T>(coefficient);

    // the last axis is the sample axis; every leading axis is batch (rank 1: one signal, rank 3 and up: flattened)
    const auto inputRank = input->rankOf();
    const auto numSamples = input->sizeAt(inputRank - 1);
    const auto batchSize = numSamples > 0 ? length / numSamples : 0;

    auto func = PRAGMA_THREADS_FOR {
        for (auto b = start; b < stop; b++) {
            outputPtr[b * numSamples] = inputPtr[b * numSamples];
            for (sd::LongType i = 1; i < numSamples; i++) {
                outputPtr[b * numSamples + i] = inputPtr[b * numSamples + i] -
                    coeff * inputPtr[b * numSamples + i - 1];
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1);
}

void preEmphasis(LaunchContext* context, NDArray* input,
                  double coefficient, NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    BUILD_SINGLE_SELECTOR(in->dataType(), preEmphasis_,
                          (context, in, coefficient, out),
                          SD_FLOAT_TYPES);
    audioFinish(input, in, output, out);
}

template <typename T>
static void audioNormalize_(LaunchContext* context, NDArray* input,
                             double targetLevel, bool useRms,
                             NDArray* output) {
    // the last axis is the sample axis; every leading axis is batch (rank 1: one signal, rank 3 and up: flattened)
    const auto inputRank = input->rankOf();
    const auto numSamples = input->sizeAt(inputRank - 1);
    const auto batchSize = numSamples > 0 ? input->lengthOf() / numSamples : 0;

    auto inputPtr = input->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();
    const T target = static_cast<T>(targetLevel);

    auto func = PRAGMA_THREADS_FOR {
        for (auto b = start; b < stop; b++) {
            T currentLevel;

            if (useRms) {
                T sumSq = 0;
                for (sd::LongType i = 0; i < numSamples; i++) {
                    T val = inputPtr[b * numSamples + i];
                    sumSq += val * val;
                }
                currentLevel = sd::math::sd_sqrt<T, T>(sumSq / static_cast<T>(numSamples));
            } else {
                currentLevel = 0;
                for (sd::LongType i = 0; i < numSamples; i++) {
                    T absVal = std::abs(inputPtr[b * numSamples + i]);
                    if (absVal > currentLevel) currentLevel = absVal;
                }
            }

            // the guard is compared at double: T(1e-10) is not representable in every float storage type
            T scale = (static_cast<double>(currentLevel) > 1e-10) ? target / currentLevel : static_cast<T>(0);

            for (sd::LongType i = 0; i < numSamples; i++) {
                outputPtr[b * numSamples + i] = inputPtr[b * numSamples + i] * scale;
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1);
}

void audioNormalize(LaunchContext* context, NDArray* input,
                     double targetLevel, bool useRms,
                     NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    BUILD_SINGLE_SELECTOR(in->dataType(), audioNormalize_,
                          (context, in, targetLevel, useRms, out),
                          SD_FLOAT_TYPES);
    audioFinish(input, in, output, out);
}

template <typename T>
static void aWeighting_(LaunchContext* context, NDArray* frequencies,
                         NDArray* output) {
    auto freqPtr = frequencies->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();
    const auto length = frequencies->lengthOf();
    // Logical index -> each operand's own coordinates and strides: a frequencies view (or an
    // F-order output) is read and written where it lives, not as a dense C buffer.
    const auto xRank = frequencies->rankOf();
    const auto zRank = output->rankOf();
    const auto xShape = frequencies->shapeOf();
    const auto zShape = output->shapeOf();
    const auto xStrides = frequencies->stridesOf();
    const auto zStrides = output->stridesOf();

    auto func = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; i++) {
            sd::LongType xCoords[SD_MAX_RANK] = {};
            sd::LongType zCoords[SD_MAX_RANK] = {};
            sd::LongType xOffset = 0;
            sd::LongType zOffset = 0;
            INDEX2COORDS(i, xRank, xShape, xCoords);
            COORDS2INDEX(xRank, xStrides, xCoords, xOffset);
            INDEX2COORDS(i, zRank, zShape, zCoords);
            COORDS2INDEX(zRank, zStrides, zCoords, zOffset);

            double f = static_cast<double>(freqPtr[xOffset]);
            double f2 = f * f;

            // A-weighting formula (IEC 61672)
            double num = 12194.0 * 12194.0 * f2 * f2;
            double den = (f2 + 20.6 * 20.6) *
                         sd::math::sd_sqrt<double, double>((f2 + 107.7 * 107.7) * (f2 + 737.9 * 737.9)) *
                         (f2 + 12194.0 * 12194.0);

            double ra = (den > 1e-30) ? num / den : 0.0;
            // Convert to dB, with A-weighting reference offset
            double aWeight = (ra > 1e-30) ? 20.0 * sd::math::sd_log10_raw(ra) + 2.0 : -100.0;

            outputPtr[zOffset] = static_cast<T>(aWeight);
        }
    };

    samediff::Threads::parallel_for(func, 0, length, 1);
}

void aWeighting(LaunchContext* context, NDArray* frequencies,
                 NDArray* output) {
    BUILD_SINGLE_SELECTOR(frequencies->dataType(), aWeighting_,
                          (context, frequencies, output),
                          SD_FLOAT_TYPES);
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

    auto inputPtr = input->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();

    auto func = PRAGMA_THREADS_FOR_2D {
        for (auto b = start_x; b < stop_x; b++) {
            for (auto f = start_y; f < stop_y; f++) {
                sd::LongType frameStart = f * hopLength;

                // Autocorrelation-based pitch detection
                T maxCorr = 0;
                int bestLag = 0;

                for (int lag = minLag; lag <= maxLag && lag < frameLength; lag++) {
                    T corr = 0;
                    T normA = 0, normB = 0;
                    for (int n = 0; n < frameLength - lag; n++) {
                        T a = inputPtr[b * numSamples + frameStart + n];
                        T b_val = inputPtr[b * numSamples + frameStart + n + lag];
                        corr += a * b_val;
                        normA += a * a;
                        normB += b_val * b_val;
                    }

                    T norm = sd::math::sd_sqrt<T, T>(normA * normB);
                    // the guard is compared at double: T(1e-10) is not representable in every float storage type
                    T normalizedCorr = (static_cast<double>(norm) > 1e-10) ? corr / norm : static_cast<T>(0);

                    if (normalizedCorr > maxCorr) {
                        maxCorr = normalizedCorr;
                        bestLag = lag;
                    }
                }

                // Convert lag to frequency
                outputPtr[b * numFrames + f] = (bestLag > 0 && maxCorr > static_cast<T>(0.2))
                    ? static_cast<T>(sampleRate) / static_cast<T>(bestLag) : static_cast<T>(0);
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1, 0, numFrames, 1);
}

void pitchDetection(LaunchContext* context, NDArray* input,
                     int sampleRate, int frameLength, int hopLength,
                     double minFreq, double maxFreq,
                     NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    BUILD_SINGLE_SELECTOR(in->dataType(), pitchDetection_,
                          (context, in, sampleRate, frameLength, hopLength, minFreq, maxFreq, out),
                          SD_FLOAT_TYPES);
    audioFinish(input, in, output, out);
}

template <typename T>
static void audioResample_(LaunchContext* context, NDArray* input,
                            int origSampleRate, int targetSampleRate,
                            NDArray* output) {
    const auto inputRank = input->rankOf();
    const bool hasBatch = inputRank == 2;
    const auto batchSize = hasBatch ? input->sizeAt(0) : 1;
    const auto origSamples = hasBatch ? input->sizeAt(1) : input->sizeAt(0);
    const auto targetSamples = hasBatch ? output->sizeAt(1) : output->sizeAt(0);

    auto inputPtr = input->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();

    const double ratio = static_cast<double>(origSampleRate) / static_cast<double>(targetSampleRate);
    const int sincRadius = 8;  // Lanczos kernel half-width

    auto func = PRAGMA_THREADS_FOR_2D {
        for (auto b = start_x; b < stop_x; b++) {
            for (auto i = start_y; i < stop_y; i++) {
                double srcPos = i * ratio;
                int srcCenter = static_cast<int>(srcPos);

                T sum = 0;
                T weightSum = 0;

                for (int j = srcCenter - sincRadius + 1; j <= srcCenter + sincRadius; j++) {
                    if (j >= 0 && j < origSamples) {
                        double x = srcPos - j;
                        // Lanczos kernel: sinc(x) * sinc(x/a)
                        double weight;
                        if (std::abs(x) < 1e-10) {
                            weight = 1.0;
                        } else if (std::abs(x) < sincRadius) {
                            double pix = M_PI * x;
                            double pixOverA = M_PI * x / sincRadius;
                            weight = (std::sin(pix) / pix) * (std::sin(pixOverA) / pixOverA);
                        } else {
                            weight = 0.0;
                        }

                        sum += inputPtr[b * origSamples + j] * static_cast<T>(weight);
                        weightSum += static_cast<T>(weight);
                    }
                }

                // the guard is compared at double: T(1e-10) is not representable in every float storage type
                outputPtr[b * targetSamples + i] = (static_cast<double>(weightSum) > 1e-10)
                    ? sum / weightSum : static_cast<T>(0);
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1, 0, targetSamples, 1);
}

void audioResample(LaunchContext* context, NDArray* input,
                    int origSampleRate, int targetSampleRate,
                    NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    BUILD_SINGLE_SELECTOR(in->dataType(), audioResample_,
                          (context, in, origSampleRate, targetSampleRate, out),
                          SD_FLOAT_TYPES);
    audioFinish(input, in, output, out);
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

    // Compute mel spectrogram into a temporary buffer
    sd::LongType rawNumFrames = (numSamples - fftSize) / hopLength + 1;

    // Allocate temporary mel spectrogram buffer
    std::vector<sd::LongType> tempShape;
    if (hasBatch) {
        tempShape = {static_cast<sd::LongType>(batchSize),
                     static_cast<sd::LongType>(numMelBins),
                     static_cast<sd::LongType>(rawNumFrames)};
    } else {
        tempShape = {static_cast<sd::LongType>(numMelBins),
                     static_cast<sd::LongType>(rawNumFrames)};
    }

    NDArray tempMel(input->ordering(), tempShape, input->dataType(), context);

    // Reuse existing melSpectrogram_ for the heavy lifting (STFT + filterbank)
    melSpectrogram_<T>(context, input, sampleRate, fftSize, hopLength, numMelBins,
                       lowerEdgeHz, upperEdgeHz, 2.0, &tempMel);

    auto tempPtr = tempMel.bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();

    // For each batch: pad/trim to targetFrames, then apply Whisper log normalization
    auto func = PRAGMA_THREADS_FOR {
        for (auto b = start; b < stop; b++) {
            T* srcBatch = tempPtr + b * numMelBins * rawNumFrames;
            T* dstBatch = outputPtr + b * numMelBins * targetFrames;

            // Copy mel data to output, padding with zeros or trimming
            sd::LongType framesToCopy = std::min(rawNumFrames, static_cast<sd::LongType>(targetFrames));

            for (int m = 0; m < numMelBins; m++) {
                // Copy existing frames
                for (sd::LongType f = 0; f < framesToCopy; f++) {
                    dstBatch[m * targetFrames + f] = srcBatch[m * rawNumFrames + f];
                }
                // Zero-pad remaining frames
                for (sd::LongType f = framesToCopy; f < targetFrames; f++) {
                    dstBatch[m * targetFrames + f] = static_cast<T>(0);
                }
            }

            // Step 1: log10(max(mel, 1e-10))
            sd::LongType totalElements = numMelBins * targetFrames;
            T globalMax = static_cast<T>(-1e30);
            for (sd::LongType i = 0; i < totalElements; i++) {
                T val = dstBatch[i];
                val = val > static_cast<T>(1e-10) ? val : static_cast<T>(1e-10);
                val = static_cast<T>(sd::math::sd_log10_raw(static_cast<double>(val)));
                dstBatch[i] = val;
                if (val > globalMax) globalMax = val;
            }

            // Step 2: clamp to globalMax - 8.0
            T clampMin = globalMax - static_cast<T>(8.0);
            for (sd::LongType i = 0; i < totalElements; i++) {
                if (dstBatch[i] < clampMin) dstBatch[i] = clampMin;
            }

            // Step 3: (log_spec + 4.0) / 4.0
            for (sd::LongType i = 0; i < totalElements; i++) {
                dstBatch[i] = (dstBatch[i] + static_cast<T>(4.0)) / static_cast<T>(4.0);
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize, 1);
}

void whisperMelSpectrogram(LaunchContext* context, NDArray* input,
                            int sampleRate, int fftSize, int hopLength,
                            int numMelBins, int targetFrames,
                            double lowerEdgeHz, double upperEdgeHz,
                            NDArray* output) {
    NDArray* in = audioDenseInput(input, input->dataType());
    NDArray* out = audioDenseOutput(output, input->dataType());
    BUILD_SINGLE_SELECTOR(in->dataType(), whisperMelSpectrogram_,
                          (context, in, sampleRate, fftSize, hopLength,
                           numMelBins, targetFrames, lowerEdgeHz, upperEdgeHz, out),
                          SD_FLOAT_TYPES);
    audioFinish(input, in, output, out);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
