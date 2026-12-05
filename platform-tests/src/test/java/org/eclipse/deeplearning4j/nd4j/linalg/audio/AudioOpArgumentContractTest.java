/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.linalg.audio;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Argument and operand contracts of the framing audio ops (zero_crossing_rate, mel_spectrogram, mfcc,
 * whisper_mel_spectrogram, pitch_detection), mel_filterbank, stft and the window functions
 * (ops/declarable/generic/{audio,signal}), plus the batch layout of pre_emphasis / audio_normalize and the chroma bins
 * of chroma_features. Their helpers read every frame in full and their shape functions divide by
 * the hop, so a signal shorter than one frame, a zero hop or a non-positive size used to read past the signal or divide
 * by zero; each is rejected with a message now. The helpers also read a strided view through its own strides and
 * accept a 1-D signal where the op documents it.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class AudioOpArgumentContractTest extends BaseNd4jTestWithBackends {

    private static INDArray exec(DynamicCustomOp op) {
        return Nd4j.exec(op)[0];
    }

    // ---------------------------------------------------------------- zero_crossing_rate

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testZeroCrossingRateOfAnAlternatingSignalIsOne(Nd4jBackend backend) {
        double[] values = new double[64];
        for (int i = 0; i < values.length; i++) {
            values[i] = i % 2 == 0 ? 1.0 : -1.0;
        }
        INDArray signal = Nd4j.createFromArray(values).castTo(DataType.FLOAT);
        // a frame's rate is its sign changes over its frameLength - 1 adjacent pairs
        INDArray rates = exec(DynamicCustomOp.builder("zero_crossing_rate").addInputs(signal)
                .addIntegerArguments(4, 2).build());
        for (int f = 0; f < rates.length(); f++) {
            assertEquals(1.0, rates.getDouble(f), 1e-6, "frame " + f);
        }

        // a stride-2 view of a signal whose neighbours pair up reads as the alternating signal: the helper reads the
        // view through its own strides, not the underlying buffer in storage order
        double[] paired = new double[128];
        for (int i = 0; i < paired.length; i++) {
            paired[i] = (i % 4 < 2) ? 1.0 : -1.0;
        }
        INDArray base = Nd4j.createFromArray(paired).castTo(DataType.FLOAT).reshape('c', 1, 128);
        INDArray view = base.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 128));
        INDArray viewRates = exec(DynamicCustomOp.builder("zero_crossing_rate").addInputs(view)
                .addIntegerArguments(4, 2).build());
        for (int f = 0; f < viewRates.length(); f++) {
            assertEquals(1.0, viewRates.getDouble(f), 1e-6, "view frame " + f);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testZeroCrossingRateRejectsDegenerateFrames(Nd4jBackend backend) {
        INDArray signal = Nd4j.rand(DataType.FLOAT, 64).subi(0.5);
        // a frame needs two samples for one adjacent pair: a length of 1 divided by zero
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("zero_crossing_rate")
                .addInputs(signal).addIntegerArguments(1, 1).build()));
        // a signal shorter than one frame has none to read
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("zero_crossing_rate")
                .addInputs(signal).addIntegerArguments(128, 1).build()));
        // a zero hop
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("zero_crossing_rate")
                .addInputs(signal).addIntegerArguments(8, 0).build()));
        // a rank-3 signal
        INDArray rank3 = Nd4j.rand(DataType.FLOAT, 2, 64, 1);
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("zero_crossing_rate")
                .addInputs(rank3).addIntegerArguments(8, 4).build()));
    }

    // ---------------------------------------------------------------- mel / mfcc / pitch framing

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testFramingOpsRejectSignalsShorterThanOneFrameAndZeroSizes(Nd4jBackend backend) {
        INDArray shortSignal = Nd4j.rand(DataType.FLOAT, 32).subi(0.5);
        INDArray rank3 = Nd4j.rand(DataType.FLOAT, 2, 512, 1);

        // {sampleRate, fftSize, hopLength, numMelBins, numMfcc | targetFrames}: the signal holds 32 samples, one
        // fftSize frame of 64 is longer; the fifth argument (4) is valid for mfcc (<= numMelBins) and whisper (> 0)
        for (String op : new String[]{"mel_spectrogram", "mfcc", "whisper_mel_spectrogram"}) {
            assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder(op).addInputs(shortSignal)
                    .addIntegerArguments(16000, 64, 32, 8, 4).addFloatingPointArguments(0.0, 8000.0).build()),
                    op + ": a signal shorter than one frame");
            INDArray framedSignal = Nd4j.rand(DataType.FLOAT, 512).subi(0.5);
            assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder(op).addInputs(framedSignal)
                    .addIntegerArguments(16000, 64, 0, 8, 4).addFloatingPointArguments(0.0, 8000.0).build()),
                    op + ": a zero hop");
            assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder(op).addInputs(framedSignal)
                    .addIntegerArguments(16000, 0, 32, 8, 4).addFloatingPointArguments(0.0, 8000.0).build()),
                    op + ": a zero fftSize");
            assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder(op).addInputs(framedSignal)
                    .addIntegerArguments(16000, 64, 32, 0, 4).addFloatingPointArguments(0.0, 8000.0).build()),
                    op + ": no mel bins");
            assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder(op).addInputs(framedSignal)
                    .addIntegerArguments(0, 64, 32, 8, 4).addFloatingPointArguments(0.0, 8000.0).build()),
                    op + ": a zero sample rate");
            assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder(op).addInputs(framedSignal)
                    .addIntegerArguments(16000, 64, 32, 8, 4).addFloatingPointArguments(4000.0, 1000.0).build()),
                    op + ": an upper edge below the lower edge");
            assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder(op).addInputs(rank3)
                    .addIntegerArguments(16000, 64, 32, 8, 4).addFloatingPointArguments(0.0, 8000.0).build()),
                    op + ": a rank-3 signal");
        }

        INDArray signal = Nd4j.rand(DataType.FLOAT, 512).subi(0.5);
        // more cepstral coefficients than mel bins, and none
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("mfcc").addInputs(signal)
                .addIntegerArguments(16000, 64, 32, 8, 9).addFloatingPointArguments(0.0, 8000.0).build()));
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("mfcc").addInputs(signal)
                .addIntegerArguments(16000, 64, 32, 8, 0).addFloatingPointArguments(0.0, 8000.0).build()));
        // no target frames
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("whisper_mel_spectrogram")
                .addInputs(signal).addIntegerArguments(16000, 64, 32, 8, 0).addFloatingPointArguments(0.0, 8000.0)
                .build()));

        // pitch_detection {sampleRate, frameLength, hopLength}, tArgs {minFreq, maxFreq}
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("pitch_detection")
                .addInputs(shortSignal).addIntegerArguments(16000, 64, 32).addFloatingPointArguments(80.0, 1000.0)
                .build()), "pitch_detection: a signal shorter than one frame");
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("pitch_detection")
                .addInputs(signal).addIntegerArguments(16000, 64, 0).addFloatingPointArguments(80.0, 1000.0)
                .build()), "pitch_detection: a zero hop");
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("pitch_detection")
                .addInputs(signal).addIntegerArguments(16000, 0, 32).addFloatingPointArguments(80.0, 1000.0)
                .build()), "pitch_detection: a zero frame");
        // the lag range is sampleRate / frequency: a frequency of zero has no lag
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("pitch_detection")
                .addInputs(signal).addIntegerArguments(16000, 64, 32).addFloatingPointArguments(0.0, 1000.0)
                .build()), "pitch_detection: a zero minimum frequency");
    }

    // ---------------------------------------------------------------- mel_filterbank

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMelFilterbankArgumentsAndDtype(Nd4jBackend backend) {
        INDArray filters = exec(DynamicCustomOp.builder("mel_filterbank")
                .addIntegerArguments(8, 64, 16000).addFloatingPointArguments(0.0, 8000.0).build());
        assertArrayEquals(new long[]{8, 33}, filters.shape(), "[numMelBins, fftSize / 2 + 1]");
        assertEquals(DataType.FLOAT, filters.dataType(), "FLOAT32 without a dtype argument");

        // a zero-input generator takes its type from D arg 0
        DynamicCustomOp asDouble = DynamicCustomOp.builder("mel_filterbank")
                .addIntegerArguments(8, 64, 16000).addFloatingPointArguments(0.0, 8000.0).build();
        asDouble.addDArgument(DataType.DOUBLE);
        INDArray doubleFilters = exec(asDouble);
        assertEquals(DataType.DOUBLE, doubleFilters.dataType());
        assertArrayEquals(new long[]{8, 33}, doubleFilters.shape());
        for (int m = 0; m < 8; m++) {
            for (int k = 0; k < 33; k++) {
                assertEquals(filters.getDouble(m, k), doubleFilters.getDouble(m, k), 1e-5,
                        "filter [" + m + "," + k + "]");
            }
        }

        // the integer arguments are required, and sized
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("mel_filterbank").build()));
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("mel_filterbank")
                .addIntegerArguments(8, 64).build()));
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("mel_filterbank")
                .addIntegerArguments(0, 64, 16000).build()));
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("mel_filterbank")
                .addIntegerArguments(8, 0, 16000).build()));
    }

    // ---------------------------------------------------------------- stft

    /** Naive DFT of every frame: [batch, frames, bins, 2] (real, imaginary) flattened in C order. */
    private static double[] referenceStft(double[][] signal, double[] window, int frameLength, int step,
                                          boolean onesided) {
        int batch = signal.length;
        int length = signal[0].length;
        int frames = (length - frameLength) / step + 1;
        int bins = onesided ? frameLength / 2 + 1 : frameLength;
        double[] out = new double[batch * frames * bins * 2];
        for (int b = 0; b < batch; b++) {
            for (int f = 0; f < frames; f++) {
                for (int k = 0; k < bins; k++) {
                    double re = 0.0;
                    double im = 0.0;
                    for (int n = 0; n < frameLength; n++) {
                        double v = signal[b][f * step + n] * (window != null ? window[n] : 1.0);
                        double angle = -2.0 * Math.PI * k * n / frameLength;
                        re += v * Math.cos(angle);
                        im += v * Math.sin(angle);
                    }
                    out[((b * frames + f) * bins + k) * 2] = re;
                    out[((b * frames + f) * bins + k) * 2 + 1] = im;
                }
            }
        }
        return out;
    }

    private static void assertClose(double[] expected, INDArray actual, double tolerance, String what) {
        double[] values = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        assertEquals(expected.length, values.length, what + ": length");
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], values[i], tolerance * Math.max(1.0, Math.abs(expected[i])),
                    what + " at " + i);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testStftOfAOneDimensionalDoubleSignalWithAWindowOfAnotherType(Nd4jBackend backend) {
        int length = 40, frameLength = 16, step = 8;
        Nd4j.getRandom().setSeed(91);
        INDArray signal = Nd4j.rand(DataType.DOUBLE, length).subi(0.5);
        INDArray window = Nd4j.rand(DataType.FLOAT, frameLength);

        // the helper runs in the signal's type: the window is converted to it, and the output is the framework's
        INDArray out = exec(DynamicCustomOp.builder("stft").addInputs(signal, Nd4j.scalar(step), window).build());
        assertArrayEquals(new long[]{1, (length - frameLength) / step + 1, frameLength / 2 + 1, 2}, out.shape());

        assertClose(referenceStft(new double[][]{signal.toDoubleVector()}, window.castTo(DataType.DOUBLE)
                        .toDoubleVector(), frameLength, step, true), out, 1e-4, "stft of a 1-D double signal");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testStftOfAStridedViewAndATrailingAxisMatchesTheDenseSignal(Nd4jBackend backend) {
        int length = 40, frameLength = 16, step = 8;
        Nd4j.getRandom().setSeed(92);
        INDArray base = Nd4j.rand(DataType.FLOAT, length, 2).subi(0.5);
        INDArray view = base.permute(1, 0);                 // logical [2, 40], strides {1, 2}
        INDArray dense = view.dup('c');
        INDArray window = Nd4j.ones(DataType.FLOAT, frameLength);

        INDArray fromView = exec(DynamicCustomOp.builder("stft").addInputs(view, Nd4j.scalar(step), window).build());
        INDArray fromDense = exec(DynamicCustomOp.builder("stft").addInputs(dense, Nd4j.scalar(step), window).build());
        assertArrayEquals(fromDense.shape(), fromView.shape());
        assertClose(fromDense.castTo(DataType.DOUBLE).dup('c').data().asDouble(), fromView, 1e-6,
                "stft of a strided view");

        // a rank-3 signal [batch, length, 1] has the layout of [batch, length]
        INDArray withTrailingAxis = dense.reshape('c', 2, length, 1);
        INDArray fromTrailing = exec(DynamicCustomOp.builder("stft")
                .addInputs(withTrailingAxis, Nd4j.scalar(step), window).build());
        assertClose(fromDense.castTo(DataType.DOUBLE).dup('c').data().asDouble(), fromTrailing, 1e-6,
                "stft of a [batch, length, 1] signal");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testStftRejectsOperandsOfWrongExtents(Nd4jBackend backend) {
        INDArray signal = Nd4j.rand(DataType.FLOAT, 2, 40).subi(0.5);
        INDArray window = Nd4j.ones(DataType.FLOAT, 16);

        // the well-formed call runs
        exec(DynamicCustomOp.builder("stft").addInputs(signal, Nd4j.scalar(8), window).build());

        // a non-positive step, a frame longer than the signal, a window that is not frame_length long, a trailing axis
        // that is not 1, and a step that is not a scalar
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("stft")
                .addInputs(signal, Nd4j.scalar(0), window).build()));
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("stft")
                .addInputs(signal, Nd4j.scalar(-4), window).build()));
        INDArray longWindow = Nd4j.ones(DataType.FLOAT, 64);
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("stft")
                .addInputs(signal, Nd4j.scalar(8), longWindow).build()));
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("stft")
                .addInputs(signal, Nd4j.scalar(8), window, Nd4j.scalar(8)).build()));
        INDArray twoChannels = Nd4j.rand(DataType.FLOAT, 2, 40, 2);
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("stft")
                .addInputs(twoChannels, Nd4j.scalar(8), window).build()));
        INDArray steps = Nd4j.createFromArray(new int[]{8, 8});
        assertThrows(RuntimeException.class, () -> exec(DynamicCustomOp.builder("stft")
                .addInputs(signal, steps, window).build()));
    }

    // ---------------------------------------------------------------- window functions

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSymmetricWindowOfOneSampleIsOne(Nd4jBackend backend) {
        // a symmetric window of one sample has a zero denominator (0 / 0 = NaN): its single value is 1, as in
        // numpy / scipy / torch
        for (String op : new String[]{"hann_window", "hamming_window", "blackman_window"}) {
            INDArray window = exec(DynamicCustomOp.builder(op).addInputs(Nd4j.scalar(1)).addIntegerArguments(0)
                    .build());
            assertArrayEquals(new long[]{1}, window.shape(), op);
            assertEquals(1.0, window.getDouble(0), 0.0, op + " of one sample, symmetric");

            // the neighbouring case is untouched: a periodic window of four samples is finite
            INDArray periodic = exec(DynamicCustomOp.builder(op).addInputs(Nd4j.scalar(4)).addIntegerArguments(1)
                    .build());
            assertTrue(Double.isFinite(periodic.getDouble(0)) && Double.isFinite(periodic.getDouble(3)),
                    op + " of four samples, periodic, must be finite");
        }
    }

    // ---------------------------------------------------------------- pre_emphasis / audio_normalize / chroma_features

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPreEmphasisAndAudioNormalizeTreatEveryLeadingAxisAsBatch(Nd4jBackend backend) {
        // The sample axis is the last: a [2, 3, 8] signal is six signals of eight samples. The helpers took every rank
        // above 2 for ONE signal of 48 samples, so pre-emphasis ran across the row boundaries and the normalisation
        // scaled all rows by one level.
        Nd4j.getRandom().setSeed(93);
        INDArray rank3 = Nd4j.rand(DataType.FLOAT, 2, 3, 8).subi(0.5);
        INDArray rows = rank3.reshape('c', 6, 8);

        INDArray emphasised = exec(DynamicCustomOp.builder("pre_emphasis").addInputs(rank3)
                .addFloatingPointArguments(0.9).build());
        INDArray emphasisedRows = exec(DynamicCustomOp.builder("pre_emphasis").addInputs(rows)
                .addFloatingPointArguments(0.9).build());
        assertArrayEquals(new long[]{2, 3, 8}, emphasised.shape());
        assertClose(emphasisedRows.castTo(DataType.DOUBLE).dup('c').data().asDouble(), emphasised, 1e-6,
                "pre_emphasis of a rank-3 signal");

        for (int useRms : new int[]{0, 1}) {
            INDArray normalised = exec(DynamicCustomOp.builder("audio_normalize").addInputs(rank3)
                    .addFloatingPointArguments(0.5).addIntegerArguments(useRms).build());
            INDArray normalisedRows = exec(DynamicCustomOp.builder("audio_normalize").addInputs(rows)
                    .addFloatingPointArguments(0.5).addIntegerArguments(useRms).build());
            assertArrayEquals(new long[]{2, 3, 8}, normalised.shape());
            assertClose(normalisedRows.castTo(DataType.DOUBLE).dup('c').data().asDouble(), normalised, 1e-6,
                    "audio_normalize of a rank-3 signal, useRms=" + useRms);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testChromaFeaturesSplitTheOctaveIntoNumChromaBins(Nd4jBackend backend) {
        // A frequency bin lands in chroma bin floor(numChroma * log2(f / 261.63)) mod numChroma. The helper kept 12 in
        // that modulus, so with numChroma = 24 only the first twelve chroma bins were ever filled.
        int sampleRate = 22050, fftSize = 2048, numFreqBins = 64;
        for (int numChroma : new int[]{12, 24, 7}) {
            boolean upperHalfFilled = false;
            for (int bin = 1; bin < numFreqBins; bin++) {
                INDArray spectrogram = Nd4j.zeros(DataType.FLOAT, 1, numFreqBins, 1);
                spectrogram.putScalar(new long[]{0, bin, 0}, 1.0);
                INDArray chroma = exec(DynamicCustomOp.builder("chroma_features").addInputs(spectrogram)
                        .addIntegerArguments(sampleRate, fftSize, numChroma).build());
                assertArrayEquals(new long[]{1, numChroma, 1}, chroma.shape());

                double hz = (double) bin * sampleRate / fftSize;
                double position = numChroma * (Math.log(hz / 261.63) / Math.log(2.0));
                int expected = (int) ((position + 100.0 * numChroma) % numChroma);
                for (int c = 0; c < numChroma; c++) {
                    assertEquals(c == expected ? 1.0 : 0.0, chroma.getDouble(0, c, 0), 0.0,
                            "numChroma " + numChroma + ", frequency bin " + bin + ", chroma bin " + c);
                }
                upperHalfFilled |= expected >= numChroma / 2;
            }
            assertTrue(upperHalfFilled, "numChroma " + numChroma + ": the upper half of the chroma bins is never filled");
        }
    }
}
