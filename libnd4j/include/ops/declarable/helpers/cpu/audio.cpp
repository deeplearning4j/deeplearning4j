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
#include <system/Environment.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail

namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void audioRunSpinOrParallel_(LongType numItems, LongType workOps, Fn&& runRange) {
    if (numItems <= 0) return;
    const int maxMaster = std::max(1, static_cast<int>(sd::Environment::getInstance().maxMasterThreads()));
    if (numItems <= 1 || workOps < 8192 || maxMaster <= 1) {
        runRange(0, numItems);
        return;
    }
    const bool useWide = (workOps >= 65536);
    const int poolMax = useWide ? sd::detail::cpuWideSpinPoolMaxThreads() : 8;
    const int nW = static_cast<int>(std::min<LongType>(
        numItems, std::min<LongType>(maxMaster, std::min<int>(useWide ? 16 : 8, std::max(1, poolMax)))));
    if (nW >= 2) {
        using FnT = typename std::remove_reference<Fn>::type;
        struct SpinCtx {
            FnT* fn;
            LongType total;
            int workers;
        } ctx{&runRange, numItems, nW};
        auto spinFn = +[](int tid, void* raw) {
            auto* c = static_cast<SpinCtx*>(raw);
            const LongType s0 = (static_cast<LongType>(tid) * c->total) / c->workers;
            const LongType s1 = (static_cast<LongType>(tid + 1) * c->total) / c->workers;
            if (s0 < s1) (*c->fn)(s0, s1);
        };
        const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                                 : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
        if (ran) return;
    }
    auto func = PRAGMA_THREADS_FOR { runRange(static_cast<LongType>(start), static_cast<LongType>(stop)); };
    samediff::Threads::parallel_tad(func, 0, numItems);
}
}  // namespace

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

    // Build mel filterbank + sparse non-zero bin bounds [kStart, kEnd) per mel filter (0-ULP identical)
    std::vector<T> melFb(static_cast<size_t>(numMelBins) * static_cast<size_t>(numFreqBins), static_cast<T>(0));
    std::vector<int> melKStart(static_cast<size_t>(numMelBins), numFreqBins);
    std::vector<int> melKEnd(static_cast<size_t>(numMelBins), 0);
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
            int ks = numFreqBins, ke = 0;
            for (int k = 0; k < numFreqBins; k++) {
                double freq = static_cast<double>(k);
                T w = static_cast<T>(0);
                if (freq >= fLeft && freq <= fCenter && fCenter > fLeft)
                    w = static_cast<T>((freq - fLeft) / (fCenter - fLeft));
                else if (freq > fCenter && freq <= fRight && fRight > fCenter)
                    w = static_cast<T>((fRight - freq) / (fRight - fCenter));
                if (w != static_cast<T>(0)) {
                    melFb[static_cast<size_t>(m) * static_cast<size_t>(numFreqBins) + static_cast<size_t>(k)] = w;
                    if (k < ks) ks = k;
                    ke = k + 1;
                }
            }
            melKStart[static_cast<size_t>(m)] = ks;
            melKEnd[static_cast<size_t>(m)] = ke;
        }
    }

    // Hann window
    std::vector<T> window(static_cast<size_t>(fftSize));
    for (int i = 0; i < fftSize; i++)
        window[static_cast<size_t>(i)] = static_cast<T>(0.5 * (1.0 - std::cos(2.0 * M_PI * i / fftSize)));

    // Precompute DFT cosine & sine tables once outside the frame loop (exact same angle/trig ops)
    std::vector<T> cosTable(static_cast<size_t>(numFreqBins) * static_cast<size_t>(fftSize));
    std::vector<T> sinTable(static_cast<size_t>(numFreqBins) * static_cast<size_t>(fftSize));
    audioRunSpinOrParallel_(static_cast<LongType>(numFreqBins),
                            static_cast<LongType>(numFreqBins) * static_cast<LongType>(fftSize) * 8,
                            [&](LongType k0, LongType k1) {
        for (LongType k = k0; k < k1; ++k) {
            T* cRow = cosTable.data() + static_cast<size_t>(k) * static_cast<size_t>(fftSize);
            T* sRow = sinTable.data() + static_cast<size_t>(k) * static_cast<size_t>(fftSize);
            for (int n = 0; n < fftSize; ++n) {
                T angle = static_cast<T>(-2.0 * M_PI * static_cast<double>(k) * n / fftSize);
                cRow[n] = sd::math::sd_cos<T, T>(angle);
                sRow[n] = sd::math::sd_sin<T, T>(angle);
            }
        }
    });

    const LongType totalBF = static_cast<LongType>(batchSize) * static_cast<LongType>(numFrames);
    const bool isPow2 = (power == 2.0);
    const T powerT = static_cast<T>(power);
    audioRunSpinOrParallel_(totalBF,
                            totalBF * static_cast<LongType>(numFreqBins) * static_cast<LongType>(fftSize),
                            [&](LongType bf0, LongType bf1) {
        std::vector<T> frame(static_cast<size_t>(fftSize));
        std::vector<T> powerSpec(static_cast<size_t>(numFreqBins));

        for (LongType bf = bf0; bf < bf1; ++bf) {
            const LongType b = bf / numFrames;
            const LongType f = bf - b * numFrames;
            const sd::LongType frameStart = f * hopLength;
            const T* inFrame = inputPtr + b * numSamples + frameStart;

            PRAGMA_OMP_SIMD
            for (int i = 0; i < fftSize; ++i) {
                frame[static_cast<size_t>(i)] = inFrame[i] * window[static_cast<size_t>(i)];
            }

            const T* fPtr = frame.data();
            for (int k = 0; k < numFreqBins; ++k) {
                const T* cRow = cosTable.data() + static_cast<size_t>(k) * static_cast<size_t>(fftSize);
                const T* sRow = sinTable.data() + static_cast<size_t>(k) * static_cast<size_t>(fftSize);
                T sumReal = static_cast<T>(0);
                T sumImag = static_cast<T>(0);
                for (int n = 0; n < fftSize; ++n) {
                    const T fn = fPtr[n];
                    sumReal += fn * cRow[n];
                    sumImag += fn * sRow[n];
                }
                if (isPow2) {
                    T mag = sd::math::sd_sqrt<T, T>(sumReal * sumReal + sumImag * sumImag);
                    powerSpec[static_cast<size_t>(k)] = mag * mag;
                } else {
                    T mag = sd::math::sd_sqrt<T, T>(sumReal * sumReal + sumImag * sumImag);
                    powerSpec[static_cast<size_t>(k)] = static_cast<T>(sd::math::sd_pow<T, T, T>(mag, powerT));
                }
            }

            T* outBase = outputPtr + b * numMelBins * numFrames + f;
            for (int m = 0; m < numMelBins; ++m) {
                const int ks = melKStart[static_cast<size_t>(m)];
                const int ke = melKEnd[static_cast<size_t>(m)];
                const T* fbRow = melFb.data() + static_cast<size_t>(m) * static_cast<size_t>(numFreqBins);
                T sum = static_cast<T>(0);
                for (int k = ks; k < ke; ++k) {
                    sum += fbRow[k] * powerSpec[static_cast<size_t>(k)];
                }
                outBase[static_cast<LongType>(m) * numFrames] = sum;
            }
        }
    });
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

    // Build mel filterbank + sparse non-zero bin bounds
    std::vector<T> melFb(static_cast<size_t>(numMelBins) * static_cast<size_t>(numFreqBins), static_cast<T>(0));
    std::vector<int> melKStart(static_cast<size_t>(numMelBins), numFreqBins);
    std::vector<int> melKEnd(static_cast<size_t>(numMelBins), 0);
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
            int ks = numFreqBins, ke = 0;
            for (int k = 0; k < numFreqBins; k++) {
                double freq = static_cast<double>(k);
                T w = static_cast<T>(0);
                if (freq >= fLeft && freq <= fCenter && fCenter > fLeft)
                    w = static_cast<T>((freq - fLeft) / (fCenter - fLeft));
                else if (freq > fCenter && freq <= fRight && fRight > fCenter)
                    w = static_cast<T>((fRight - freq) / (fRight - fCenter));
                if (w != static_cast<T>(0)) {
                    melFb[static_cast<size_t>(m) * static_cast<size_t>(numFreqBins) + static_cast<size_t>(k)] = w;
                    if (k < ks) ks = k;
                    ke = k + 1;
                }
            }
            melKStart[static_cast<size_t>(m)] = ks;
            melKEnd[static_cast<size_t>(m)] = ke;
        }
    }

    // Hann window
    std::vector<T> window(static_cast<size_t>(fftSize));
    for (int i = 0; i < fftSize; i++)
        window[static_cast<size_t>(i)] = static_cast<T>(0.5 * (1.0 - std::cos(2.0 * M_PI * i / fftSize)));

    // Precompute DFT trig tables & DCT-II cosine table once
    std::vector<T> cosTable(static_cast<size_t>(numFreqBins) * static_cast<size_t>(fftSize));
    std::vector<T> sinTable(static_cast<size_t>(numFreqBins) * static_cast<size_t>(fftSize));
    audioRunSpinOrParallel_(static_cast<LongType>(numFreqBins),
                            static_cast<LongType>(numFreqBins) * static_cast<LongType>(fftSize) * 8,
                            [&](LongType k0, LongType k1) {
        for (LongType k = k0; k < k1; ++k) {
            T* cRow = cosTable.data() + static_cast<size_t>(k) * static_cast<size_t>(fftSize);
            T* sRow = sinTable.data() + static_cast<size_t>(k) * static_cast<size_t>(fftSize);
            for (int n = 0; n < fftSize; ++n) {
                T angle = static_cast<T>(-2.0 * M_PI * static_cast<double>(k) * n / fftSize);
                cRow[n] = sd::math::sd_cos<T, T>(angle);
                sRow[n] = sd::math::sd_sin<T, T>(angle);
            }
        }
    });
    std::vector<double> dctCos(static_cast<size_t>(numMfcc) * static_cast<size_t>(numMelBins));
    for (int c = 0; c < numMfcc; ++c) {
        for (int m = 0; m < numMelBins; ++m) {
            dctCos[static_cast<size_t>(c) * static_cast<size_t>(numMelBins) + static_cast<size_t>(m)] =
                std::cos(M_PI * c * (m + 0.5) / numMelBins);
        }
    }

    const LongType totalBF = static_cast<LongType>(batchSize) * static_cast<LongType>(numFrames);
    audioRunSpinOrParallel_(totalBF,
                            totalBF * static_cast<LongType>(numFreqBins) * static_cast<LongType>(fftSize),
                            [&](LongType bf0, LongType bf1) {
        std::vector<T> frame(static_cast<size_t>(fftSize));
        std::vector<T> powerSpec(static_cast<size_t>(numFreqBins));
        std::vector<T> melEnergies(static_cast<size_t>(numMelBins));

        for (LongType bf = bf0; bf < bf1; ++bf) {
            const LongType b = bf / numFrames;
            const LongType f = bf - b * numFrames;
            const sd::LongType frameStart = f * hopLength;
            const T* inFrame = inputPtr + b * numSamples + frameStart;

            PRAGMA_OMP_SIMD
            for (int i = 0; i < fftSize; ++i) {
                frame[static_cast<size_t>(i)] = inFrame[i] * window[static_cast<size_t>(i)];
            }

            const T* fPtr = frame.data();
            for (int k = 0; k < numFreqBins; ++k) {
                const T* cRow = cosTable.data() + static_cast<size_t>(k) * static_cast<size_t>(fftSize);
                const T* sRow = sinTable.data() + static_cast<size_t>(k) * static_cast<size_t>(fftSize);
                T sumReal = static_cast<T>(0);
                T sumImag = static_cast<T>(0);
                for (int n = 0; n < fftSize; ++n) {
                    const T fn = fPtr[n];
                    sumReal += fn * cRow[n];
                    sumImag += fn * sRow[n];
                }
                powerSpec[static_cast<size_t>(k)] = sumReal * sumReal + sumImag * sumImag;
            }

            for (int m = 0; m < numMelBins; ++m) {
                const int ks = melKStart[static_cast<size_t>(m)];
                const int ke = melKEnd[static_cast<size_t>(m)];
                const T* fbRow = melFb.data() + static_cast<size_t>(m) * static_cast<size_t>(numFreqBins);
                T sum = static_cast<T>(0);
                for (int k = ks; k < ke; ++k) {
                    sum += fbRow[k] * powerSpec[static_cast<size_t>(k)];
                }
                melEnergies[static_cast<size_t>(m)] = sd::math::sd_log<T, T>(sd::math::sd_max<T>(sum, static_cast<T>(1e-10)));
            }

            T* outBase = outputPtr + b * numMfcc * numFrames + f;
            for (int c = 0; c < numMfcc; ++c) {
                const double* dRow = dctCos.data() + static_cast<size_t>(c) * static_cast<size_t>(numMelBins);
                T sum = static_cast<T>(0);
                for (int m = 0; m < numMelBins; ++m) {
                    sum += melEnergies[static_cast<size_t>(m)] * dRow[m];
                }
                outBase[static_cast<LongType>(c) * numFrames] = sum;
            }
        }
    });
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

    // Hann window + precomputed windowSum (invariant across iterations) + DFT/IDFT trig tables
    std::vector<T> window(static_cast<size_t>(fftSize));
    std::vector<T> windowSq(static_cast<size_t>(fftSize));
    for (int i = 0; i < fftSize; i++) {
        window[static_cast<size_t>(i)] = static_cast<T>(0.5 * (1.0 - std::cos(2.0 * M_PI * i / fftSize)));
        windowSq[static_cast<size_t>(i)] = window[static_cast<size_t>(i)] * window[static_cast<size_t>(i)];
    }

    std::vector<T> windowSum(static_cast<size_t>(numSamples), static_cast<T>(0));
    for (sd::LongType f = 0; f < numFrames; ++f) {
        const sd::LongType frameStart = f * hopLength;
        for (int n = 0; n < fftSize; ++n) {
            windowSum[static_cast<size_t>(frameStart + n)] += windowSq[static_cast<size_t>(n)];
        }
    }

    // Precompute IDFT [fftSize, numFreqBins] and DFT [numFreqBins, fftSize] trig tables once
    std::vector<double> invCos(static_cast<size_t>(fftSize) * static_cast<size_t>(numFreqBins));
    std::vector<double> invSin(static_cast<size_t>(fftSize) * static_cast<size_t>(numFreqBins));
    std::vector<double> fwdCos(static_cast<size_t>(numFreqBins) * static_cast<size_t>(fftSize));
    std::vector<double> fwdSin(static_cast<size_t>(numFreqBins) * static_cast<size_t>(fftSize));
    for (int n = 0; n < fftSize; ++n) {
        for (int k = 0; k < numFreqBins; ++k) {
            const double anglePos = static_cast<double>(static_cast<T>(2.0 * M_PI * k * n / fftSize));
            invCos[static_cast<size_t>(n) * static_cast<size_t>(numFreqBins) + static_cast<size_t>(k)] = std::cos(anglePos);
            invSin[static_cast<size_t>(n) * static_cast<size_t>(numFreqBins) + static_cast<size_t>(k)] = std::sin(anglePos);
            const double angleNeg = static_cast<double>(static_cast<T>(-2.0 * M_PI * k * n / fftSize));
            fwdCos[static_cast<size_t>(k) * static_cast<size_t>(fftSize) + static_cast<size_t>(n)] = std::cos(angleNeg);
            fwdSin[static_cast<size_t>(k) * static_cast<size_t>(fftSize) + static_cast<size_t>(n)] = std::sin(angleNeg);
        }
    }

    const T invFft = static_cast<T>(1) / static_cast<T>(fftSize);
    for (sd::LongType b = 0; b < batchSize; b++) {
        std::vector<T> phase(static_cast<size_t>(numFreqBins * numFrames), static_cast<T>(0));
        std::vector<T> signal(static_cast<size_t>(numSamples), static_cast<T>(0));
        std::vector<T> frameRecon(static_cast<size_t>(numFrames * fftSize));

        for (int iter = 0; iter < numIterations; iter++) {
            // ISTFT per frame in parallel, then deterministic overlap-add into signal
            audioRunSpinOrParallel_(numFrames,
                                    numFrames * static_cast<LongType>(fftSize) * static_cast<LongType>(numFreqBins),
                                    [&](LongType f0, LongType f1) {
                std::vector<double> re(static_cast<size_t>(numFreqBins));
                std::vector<double> im(static_cast<size_t>(numFreqBins));
                for (LongType f = f0; f < f1; ++f) {
                    for (int k = 0; k < numFreqBins; ++k) {
                        const double mag = static_cast<double>(magPtr[b * numFreqBins * numFrames + k * numFrames + f]);
                        const double ph = static_cast<double>(phase[static_cast<size_t>(k * numFrames + f)]);
                        re[static_cast<size_t>(k)] = mag * std::cos(ph);
                        im[static_cast<size_t>(k)] = mag * std::sin(ph);
                    }
                    T* outF = frameRecon.data() + static_cast<size_t>(f * fftSize);
                    for (int n = 0; n < fftSize; ++n) {
                        const double* cRow = invCos.data() + static_cast<size_t>(n * numFreqBins);
                        const double* sRow = invSin.data() + static_cast<size_t>(n * numFreqBins);
                        double sum = 0.0;
                        PRAGMA_OMP_SIMD
                        for (int k = 0; k < numFreqBins; ++k) {
                            sum += re[static_cast<size_t>(k)] * cRow[k] - im[static_cast<size_t>(k)] * sRow[k];
                        }
                        outF[n] = window[static_cast<size_t>(n)] * static_cast<T>(sum) * invFft;
                    }
                }
            });

            std::fill(signal.begin(), signal.end(), static_cast<T>(0));
            for (sd::LongType f = 0; f < numFrames; ++f) {
                const sd::LongType frameStart = f * hopLength;
                const T* srcF = frameRecon.data() + static_cast<size_t>(f * fftSize);
                PRAGMA_OMP_SIMD
                for (int n = 0; n < fftSize; ++n) {
                    signal[static_cast<size_t>(frameStart + n)] += srcF[n];
                }
            }

            // Normalize by window sum
            for (sd::LongType i = 0; i < numSamples; i++) {
                if (windowSum[static_cast<size_t>(i)] > static_cast<T>(1e-8))
                    signal[static_cast<size_t>(i)] /= windowSum[static_cast<size_t>(i)];
            }

            // STFT: compute phase from current signal estimate in parallel across frames
            if (iter < numIterations - 1) {
                audioRunSpinOrParallel_(numFrames,
                                        numFrames * static_cast<LongType>(numFreqBins) * static_cast<LongType>(fftSize),
                                        [&](LongType f0, LongType f1) {
                    std::vector<double> wFrame(static_cast<size_t>(fftSize));
                    for (LongType f = f0; f < f1; ++f) {
                        const sd::LongType frameStart = f * hopLength;
                        for (int n = 0; n < fftSize; ++n) {
                            wFrame[static_cast<size_t>(n)] =
                                static_cast<double>(signal[static_cast<size_t>(frameStart + n)] * window[static_cast<size_t>(n)]);
                        }
                        for (int k = 0; k < numFreqBins; ++k) {
                            const double* cRow = fwdCos.data() + static_cast<size_t>(k * fftSize);
                            const double* sRow = fwdSin.data() + static_cast<size_t>(k * fftSize);
                            double sumReal = 0.0, sumImag = 0.0;
                            PRAGMA_OMP_SIMD
                            for (int n = 0; n < fftSize; ++n) {
                                const double v = wFrame[static_cast<size_t>(n)];
                                sumReal += v * cRow[n];
                                sumImag += v * sRow[n];
                            }
                            phase[static_cast<size_t>(k * numFrames + f)] =
                                static_cast<T>(std::atan2(sumImag, sumReal));
                        }
                    }
                });
            }
        }

        // Copy to output
        std::memcpy(outputPtr + b * numSamples, signal.data(), static_cast<size_t>(numSamples) * sizeof(T));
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
    if (batchSize <= 0 || numFrames <= 0) return;
    const T freqScale = static_cast<T>(sampleRate) / static_cast<T>(fftSize);
    std::vector<T> freqs(static_cast<size_t>(numFreqBins));
    for (sd::LongType k = 0; k < numFreqBins; k++) {
        freqs[static_cast<size_t>(k)] = static_cast<T>(k) * freqScale;
    }

    const T* inputPtr = input->bufferAsT<T>();
    T* outputPtr = output->bufferAsT<T>();
    constexpr sd::LongType kFrameTile = 32;
    const sd::LongType tilesPerBatch = (numFrames + kFrameTile - 1) / kFrameTile;
    const sd::LongType totalTiles = batchSize * tilesPerBatch;
    const sd::LongType workOps = batchSize * numFrames * std::max<sd::LongType>(1, numFreqBins) * 2;

    audioRunSpinOrParallel_(totalTiles, workOps, [&](sd::LongType startTile, sd::LongType endTile) {
        T weighted[kFrameTile];
        T magSum[kFrameTile];
        for (sd::LongType tileIdx = startTile; tileIdx < endTile; tileIdx++) {
            const sd::LongType b = tileIdx / tilesPerBatch;
            const sd::LongType f0 = (tileIdx % tilesPerBatch) * kFrameTile;
            const sd::LongType len = std::min<sd::LongType>(kFrameTile, numFrames - f0);
            for (sd::LongType t = 0; t < len; t++) {
                weighted[t] = static_cast<T>(0);
                magSum[t] = static_cast<T>(0);
            }
            const T* batchIn = inputPtr + b * numFreqBins * numFrames + f0;
            // Unit-stride across frame tile in exact ascending-k order (0-ULP bit-identical).
            for (sd::LongType k = 0; k < numFreqBins; k++) {
                const T freq = freqs[static_cast<size_t>(k)];
                const T* row = batchIn + k * numFrames;
                for (sd::LongType t = 0; t < len; t++) {
                    const T mag = row[t];
                    weighted[t] += freq * mag;
                    magSum[t] += mag;
                }
            }
            T* outRow = outputPtr + b * numFrames + f0;
            for (sd::LongType t = 0; t < len; t++) {
                // the guard is compared at double: T(1e-10) is not representable in every float storage type
                outRow[t] = (static_cast<double>(magSum[t]) > 1e-10)
                    ? weighted[t] / magSum[t] : static_cast<T>(0);
            }
        }
    });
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
    if (batchSize <= 0 || numFrames <= 0) return;
    const T freqScale = static_cast<T>(sampleRate) / static_cast<T>(fftSize);
    const T threshold = static_cast<T>(rolloffPercent);

    const T* inputPtr = input->bufferAsT<T>();
    T* outputPtr = output->bufferAsT<T>();
    constexpr sd::LongType kFrameTile = 32;
    const sd::LongType tilesPerBatch = (numFrames + kFrameTile - 1) / kFrameTile;
    const sd::LongType totalTiles = batchSize * tilesPerBatch;
    const sd::LongType workOps = batchSize * numFrames * std::max<sd::LongType>(1, numFreqBins) * 2;

    audioRunSpinOrParallel_(totalTiles, workOps, [&](sd::LongType startTile, sd::LongType endTile) {
        T totalEnergy[kFrameTile];
        T targetEnergy[kFrameTile];
        T cumEnergy[kFrameTile];
        T rolloffFreq[kFrameTile];
        uint8_t done[kFrameTile];
        for (sd::LongType tileIdx = startTile; tileIdx < endTile; tileIdx++) {
            const sd::LongType b = tileIdx / tilesPerBatch;
            const sd::LongType f0 = (tileIdx % tilesPerBatch) * kFrameTile;
            const sd::LongType len = std::min<sd::LongType>(kFrameTile, numFrames - f0);
            for (sd::LongType t = 0; t < len; t++) {
                totalEnergy[t] = static_cast<T>(0);
                cumEnergy[t] = static_cast<T>(0);
                rolloffFreq[t] = static_cast<T>(0);
                done[t] = 0;
            }
            const T* batchIn = inputPtr + b * numFreqBins * numFrames + f0;
            for (sd::LongType k = 0; k < numFreqBins; k++) {
                const T* row = batchIn + k * numFrames;
                for (sd::LongType t = 0; t < len; t++) {
                    totalEnergy[t] += row[t];
                }
            }
            for (sd::LongType t = 0; t < len; t++) {
                targetEnergy[t] = threshold * totalEnergy[t];
            }
            sd::LongType remaining = len;
            for (sd::LongType k = 0; k < numFreqBins && remaining > 0; k++) {
                const T* row = batchIn + k * numFrames;
                const T freq = static_cast<T>(k) * freqScale;
                for (sd::LongType t = 0; t < len; t++) {
                    if (done[t]) continue;
                    cumEnergy[t] += row[t];
                    if (cumEnergy[t] >= targetEnergy[t]) {
                        rolloffFreq[t] = freq;
                        done[t] = 1;
                        remaining--;
                    }
                }
            }
            T* outRow = outputPtr + b * numFrames + f0;
            for (sd::LongType t = 0; t < len; t++) {
                outRow[t] = rolloffFreq[t];
            }
        }
    });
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
    if (batchSize <= 0 || numFrames <= 0 || numChroma <= 0) return;

    const T* inputPtr = input->bufferAsT<T>();
    T* outputPtr = output->bufferAsT<T>();

    // Precompute frequency-to-chroma mapping
    std::vector<int> chromaMap(static_cast<size_t>(numFreqBins));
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
            chromaMap[static_cast<size_t>(k)] = chromaBin % numChroma;
        } else {
            chromaMap[static_cast<size_t>(k)] = 0;
        }
    }

    constexpr sd::LongType kFrameTile = 64;
    const sd::LongType tilesPerBatch = (numFrames + kFrameTile - 1) / kFrameTile;
    const sd::LongType totalTiles = batchSize * tilesPerBatch;
    const sd::LongType workOps = batchSize * numFrames * std::max<sd::LongType>(1, numFreqBins);

    audioRunSpinOrParallel_(totalTiles, workOps, [&](sd::LongType startTile, sd::LongType endTile) {
        for (sd::LongType tileIdx = startTile; tileIdx < endTile; tileIdx++) {
            const sd::LongType b = tileIdx / tilesPerBatch;
            const sd::LongType f0 = (tileIdx % tilesPerBatch) * kFrameTile;
            const sd::LongType len = std::min<sd::LongType>(kFrameTile, numFrames - f0);
            T* batchOut = outputPtr + b * numChroma * numFrames + f0;
            const T* batchIn = inputPtr + b * numFreqBins * numFrames + f0;
            for (int c = 0; c < numChroma; c++) {
                std::fill_n(batchOut + static_cast<sd::LongType>(c) * numFrames, len, static_cast<T>(0));
            }
            // Accumulate magnitudes contiguously across frame tile in exact ascending-k order (0-ULP bit-identical).
            for (sd::LongType k = 1; k < numFreqBins; k++) {
                const T* inRow = batchIn + k * numFrames;
                T* outRow = batchOut + static_cast<sd::LongType>(chromaMap[static_cast<size_t>(k)]) * numFrames;
                for (sd::LongType t = 0; t < len; t++) {
                    outRow[t] += inRow[t];
                }
            }
        }
    });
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
    if (batchSize <= 0 || numFrames <= 0) return;

    const T* inputPtr = input->bufferAsT<T>();
    T* outputPtr = output->bufferAsT<T>();
    const T denom = static_cast<T>(frameLength - 1);
    const sd::LongType totalBF = batchSize * numFrames;

    audioRunSpinOrParallel_(totalBF, totalBF * std::max<sd::LongType>(1, frameLength),
                            [&](sd::LongType startBF, sd::LongType endBF) {
        for (sd::LongType idx = startBF; idx < endBF; idx++) {
            const sd::LongType b = idx / numFrames;
            const sd::LongType f = idx % numFrames;
            const T* frame = inputPtr + b * numSamples + f * hopLength;
            int crossings = 0;
            T prev = frame[0];
            for (int i = 1; i < frameLength; i++) {
                const T curr = frame[i];
                if ((curr >= static_cast<T>(0) && prev < static_cast<T>(0)) ||
                    (curr < static_cast<T>(0) && prev >= static_cast<T>(0))) {
                    crossings++;
                }
                prev = curr;
            }
            outputPtr[idx] = static_cast<T>(crossings) / denom;
        }
    });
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
    const T* inputPtr = input->bufferAsT<T>();
    T* outputPtr = output->bufferAsT<T>();
    const T coeff = static_cast<T>(coefficient);

    // the last axis is the sample axis; every leading axis is batch (rank 1: one signal, rank 3 and up: flattened)
    const auto inputRank = input->rankOf();
    const auto numSamples = input->sizeAt(inputRank - 1);
    const auto batchSize = numSamples > 0 ? length / numSamples : 0;
    if (batchSize <= 0) return;

    audioRunSpinOrParallel_(batchSize, length * 2, [&](sd::LongType startB, sd::LongType endB) {
        for (sd::LongType b = startB; b < endB; b++) {
            const T* inRow = inputPtr + b * numSamples;
            T* outRow = outputPtr + b * numSamples;
            outRow[0] = inRow[0];
            for (sd::LongType i = 1; i < numSamples; i++) {
                outRow[i] = inRow[i] - coeff * inRow[i - 1];
            }
        }
    });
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
    if (batchSize <= 0) return;

    const T* inputPtr = input->bufferAsT<T>();
    T* outputPtr = output->bufferAsT<T>();
    const T target = static_cast<T>(targetLevel);

    audioRunSpinOrParallel_(batchSize, input->lengthOf() * 2, [&](sd::LongType startB, sd::LongType endB) {
        for (sd::LongType b = startB; b < endB; b++) {
            const T* inRow = inputPtr + b * numSamples;
            T* outRow = outputPtr + b * numSamples;
            T currentLevel;

            if (useRms) {
                T sumSq = 0;
                for (sd::LongType i = 0; i < numSamples; i++) {
                    const T val = inRow[i];
                    sumSq += val * val;
                }
                currentLevel = sd::math::sd_sqrt<T, T>(sumSq / static_cast<T>(numSamples));
            } else {
                currentLevel = 0;
                for (sd::LongType i = 0; i < numSamples; i++) {
                    const T absVal = std::abs(inRow[i]);
                    if (absVal > currentLevel) currentLevel = absVal;
                }
            }

            // the guard is compared at double: T(1e-10) is not representable in every float storage type
            const T scale = (static_cast<double>(currentLevel) > 1e-10) ? target / currentLevel : static_cast<T>(0);

            for (sd::LongType i = 0; i < numSamples; i++) {
                outRow[i] = inRow[i] * scale;
            }
        }
    });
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
    const T* freqPtr = frequencies->bufferAsT<T>();
    T* outputPtr = output->bufferAsT<T>();
    const auto length = frequencies->lengthOf();
    if (length <= 0) return;

    constexpr double kC1 = 12194.0 * 12194.0;
    constexpr double kC2 = 20.6 * 20.6;
    constexpr double kC3 = 107.7 * 107.7;
    constexpr double kC4 = 737.9 * 737.9;

    auto evalAWeight = [](T raw) -> T {
        const double f = static_cast<double>(raw);
        const double f2 = f * f;
        // A-weighting formula (IEC 61672)
        const double num = kC1 * f2 * f2;
        const double den = (f2 + kC2) *
                           sd::math::sd_sqrt<double, double>((f2 + kC3) * (f2 + kC4)) *
                           (f2 + kC1);
        const double ra = (den > 1e-30) ? num / den : 0.0;
        // Convert to dB, with A-weighting reference offset
        const double aWeight = (ra > 1e-30) ? 20.0 * sd::math::sd_log10_raw(ra) + 2.0 : -100.0;
        return static_cast<T>(aWeight);
    };

    const bool denseC = audioIsDenseC(frequencies) && audioIsDenseC(output);
    if (denseC) {
        audioRunSpinOrParallel_(length, length * 16, [&](sd::LongType start, sd::LongType stop) {
            for (sd::LongType i = start; i < stop; i++) {
                outputPtr[i] = evalAWeight(freqPtr[i]);
            }
        });
        return;
    }

    // Logical index -> each operand's own coordinates and strides: a frequencies view (or an
    // F-order output) is read and written where it lives, not as a dense C buffer.
    const auto xRank = frequencies->rankOf();
    const auto zRank = output->rankOf();
    const auto xShape = frequencies->shapeOf();
    const auto zShape = output->shapeOf();
    const auto xStrides = frequencies->stridesOf();
    const auto zStrides = output->stridesOf();

    audioRunSpinOrParallel_(length, length * 20, [&](sd::LongType start, sd::LongType stop) {
        for (sd::LongType i = start; i < stop; i++) {
            sd::LongType xCoords[SD_MAX_RANK] = {};
            sd::LongType zCoords[SD_MAX_RANK] = {};
            sd::LongType xOffset = 0;
            sd::LongType zOffset = 0;
            INDEX2COORDS(i, xRank, xShape, xCoords);
            COORDS2INDEX(xRank, xStrides, xCoords, xOffset);
            INDEX2COORDS(i, zRank, zShape, zCoords);
            COORDS2INDEX(zRank, zStrides, zCoords, zOffset);
            outputPtr[zOffset] = evalAWeight(freqPtr[xOffset]);
        }
    });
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

    const T* inputPtr = input->bufferAsT<T>();
    T* outputPtr = output->bufferAsT<T>();
    if (batchSize <= 0 || numFrames <= 0) return;
    const sd::LongType totalBF = batchSize * numFrames;
    const int lagEnd = std::min(maxLag, frameLength - 1);
    const sd::LongType lagCount = (lagEnd >= minLag) ? static_cast<sd::LongType>(lagEnd - minLag + 1) : 0;
    const sd::LongType workOps = totalBF * std::max<sd::LongType>(1, lagCount * frameLength);

    audioRunSpinOrParallel_(totalBF, workOps, [&](sd::LongType startBF, sd::LongType endBF) {
        std::vector<T> sq(static_cast<size_t>(std::max(0, frameLength)));
        for (sd::LongType idx = startBF; idx < endBF; idx++) {
            const sd::LongType b = idx / numFrames;
            const sd::LongType f = idx % numFrames;
            const T* frame = inputPtr + b * numSamples + f * hopLength;
            for (int n = 0; n < frameLength; n++) {
                sq[static_cast<size_t>(n)] = frame[n] * frame[n];
            }

            // Autocorrelation-based pitch detection (exact ascending-n summation in T)
            T maxCorr = static_cast<T>(0);
            int bestLag = 0;
            for (int lag = minLag; lag <= lagEnd; lag++) {
                const int len = frameLength - lag;
                const T* frameLag = frame + lag;
                const T* sqLag = sq.data() + lag;
                T corr = static_cast<T>(0);
                T normA = static_cast<T>(0);
                T normB = static_cast<T>(0);
                for (int n = 0; n < len; n++) {
                    corr += frame[n] * frameLag[n];
                    normA += sq[static_cast<size_t>(n)];
                    normB += sqLag[n];
                }

                const T norm = sd::math::sd_sqrt<T, T>(normA * normB);
                // the guard is compared at double: T(1e-10) is not representable in every float storage type
                const T normalizedCorr = (static_cast<double>(norm) > 1e-10) ? corr / norm : static_cast<T>(0);

                if (normalizedCorr > maxCorr) {
                    maxCorr = normalizedCorr;
                    bestLag = lag;
                }
            }

            // Convert lag to frequency
            outputPtr[idx] = (bestLag > 0 && maxCorr > static_cast<T>(0.2))
                ? static_cast<T>(sampleRate) / static_cast<T>(bestLag) : static_cast<T>(0);
        }
    });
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
    if (batchSize <= 0 || targetSamples <= 0) return;

    const T* inputPtr = input->bufferAsT<T>();
    T* outputPtr = output->bufferAsT<T>();

    const double ratio = static_cast<double>(origSampleRate) / static_cast<double>(targetSampleRate);
    constexpr int sincRadius = 8;  // Lanczos kernel half-width
    constexpr int kMaxTaps = 2 * sincRadius;

    // Parallelize across targetSamples so Lanczos trig weights are computed once per output
    // sample and reused across every channel b in [0, batchSize) (0-ULP bit-identical).
    audioRunSpinOrParallel_(targetSamples, targetSamples * batchSize * kMaxTaps * 4,
                            [&](sd::LongType startI, sd::LongType endI) {
        T weights[kMaxTaps];
        for (sd::LongType i = startI; i < endI; i++) {
            const double srcPos = static_cast<double>(i) * ratio;
            const int srcCenter = static_cast<int>(srcPos);
            const int jStart = std::max(0, srcCenter - sincRadius + 1);
            const int jEnd = std::min(static_cast<int>(origSamples) - 1, srcCenter + sincRadius);
            const int tapCount = (jEnd >= jStart) ? (jEnd - jStart + 1) : 0;

            T weightSum = static_cast<T>(0);
            for (int t = 0; t < tapCount; t++) {
                const int j = jStart + t;
                const double x = srcPos - j;
                double weight;
                if (std::abs(x) < 1e-10) {
                    weight = 1.0;
                } else if (std::abs(x) < sincRadius) {
                    const double pix = M_PI * x;
                    const double pixOverA = M_PI * x / sincRadius;
                    weight = (std::sin(pix) / pix) * (std::sin(pixOverA) / pixOverA);
                } else {
                    weight = 0.0;
                }
                const T wT = static_cast<T>(weight);
                weights[t] = wT;
                weightSum += wT;
            }

            // the guard is compared at double: T(1e-10) is not representable in every float storage type
            const bool validWeight = (static_cast<double>(weightSum) > 1e-10);
            for (sd::LongType b = 0; b < batchSize; b++) {
                if (!validWeight) {
                    outputPtr[b * targetSamples + i] = static_cast<T>(0);
                    continue;
                }
                const T* srcRow = inputPtr + b * origSamples + jStart;
                T sum = static_cast<T>(0);
                for (int t = 0; t < tapCount; t++) {
                    sum += srcRow[t] * weights[t];
                }
                outputPtr[b * targetSamples + i] = sum / weightSum;
            }
        }
    });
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

    const T* tempPtr = tempMel.bufferAsT<T>();
    T* outputPtr = output->bufferAsT<T>();
    const sd::LongType totalElements = static_cast<sd::LongType>(numMelBins) * static_cast<sd::LongType>(targetFrames);
    const sd::LongType framesToCopy = std::min(rawNumFrames, static_cast<sd::LongType>(targetFrames));
    const T floorVal = static_cast<T>(1e-10);
    const T eight = static_cast<T>(8.0);
    const T four = static_cast<T>(4.0);

    // For each batch: pad/trim to targetFrames, then apply Whisper log normalization
    audioRunSpinOrParallel_(batchSize, batchSize * totalElements * 8, [&](sd::LongType startB, sd::LongType endB) {
        for (sd::LongType b = startB; b < endB; b++) {
            const T* srcBatch = tempPtr + b * numMelBins * rawNumFrames;
            T* dstBatch = outputPtr + b * totalElements;

            for (int m = 0; m < numMelBins; m++) {
                const T* srcRow = srcBatch + static_cast<sd::LongType>(m) * rawNumFrames;
                T* dstRow = dstBatch + static_cast<sd::LongType>(m) * targetFrames;
                if (framesToCopy > 0) {
                    std::memcpy(dstRow, srcRow, static_cast<size_t>(framesToCopy) * sizeof(T));
                }
                if (framesToCopy < targetFrames) {
                    std::fill_n(dstRow + framesToCopy, targetFrames - framesToCopy, static_cast<T>(0));
                }
            }

            // Step 1: log10(max(mel, 1e-10)) + track globalMax
            T globalMax = static_cast<T>(-1e30);
            for (sd::LongType i = 0; i < totalElements; i++) {
                T val = dstBatch[i];
                val = val > floorVal ? val : floorVal;
                val = static_cast<T>(sd::math::sd_log10_raw(static_cast<double>(val)));
                dstBatch[i] = val;
                if (val > globalMax) globalMax = val;
            }

            // Steps 2 & 3 fused: clamp to globalMax - 8.0, then (log_spec + 4.0) / 4.0 (0-ULP bit-identical)
            const T clampMin = globalMax - eight;
            for (sd::LongType i = 0; i < totalElements; i++) {
                T v = dstBatch[i];
                if (v < clampMin) v = clampMin;
                dstBatch[i] = (v + four) / four;
            }
        }
    });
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
