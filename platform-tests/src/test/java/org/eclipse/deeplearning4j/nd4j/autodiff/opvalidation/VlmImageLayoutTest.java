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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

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

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * The image layouts of vlm_image_preprocess and vlm_vision_encode (vlm_ops.cpp, headers/vlm.h).
 *
 * vlm.h documented both ops as taking [batch, channels, height, width] or [batch, height, width, channels], but
 * vlm_image_preprocess read the channel count from axis 1 and broadcast its [1, 3, 1, 1] statistics along it, so an
 * NHWC image had its HEIGHT taken for the channels: [1, 5, 4, 3] was normalised as a five-channel image with the
 * average statistics, and [1, 3, 4, 5] as three channels along its height. Integer argument 0 now names the layout: 0
 * is NCHW (the default, so a call without it behaves as before) and 1 is NHWC; the output has the input's shape and
 * layout, and any other value is rejected. The layout is never guessed from the extents. vlm_vision_encode never read
 * a layout: it normalizes the last axis of any input of rank >= 1, which is the channel axis of an NHWC image and the
 * width of an NCHW one; the cases below pin both.
 *
 * The op is composed of NDArray operators, so one definition runs on every backend (the cases run on whichever
 * backend the harness loads, CPU or CUDA). Every pixel of the exact cases is a multiple of 1/8 of magnitude at most
 * 2, and their means and deviations are powers of two (or their averages are), so each subtraction and division is
 * exact in every floating point type and those cases compare equal rather than close.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class VlmImageLayoutTest extends BaseNd4jTestWithBackends {

    private static final int NCHW = 0;
    private static final int NHWC = 1;

    private static final DataType[] FLOAT_TYPES =
            {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

    /** R, G, B means and deviations whose per-channel results are exact in every floating point type. */
    private static final double[] MEANS = {0.5, 0.25, 0.125};
    private static final double[] STDS = {2.0, 4.0, 8.0};

    /** The boxed list the builder takes: addFloatingPointArguments has overloads for Double... and List&lt;Double&gt; only. */
    private static List<Double> boxed(double... values) {
        List<Double> boxed = new ArrayList<>(values.length);
        for (double value : values)
            boxed.add(value);
        return boxed;
    }

    /** The op with the layout (null: the argument is left out) and the six statistics (none: the ImageNet defaults). */
    private static DynamicCustomOp preprocessOp(INDArray image, Integer dataFormat, double... statistics) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("vlm_image_preprocess")
                .addInputs(image);
        if (dataFormat != null)
            builder.addIntegerArguments(dataFormat.intValue());
        if (statistics.length > 0)
            builder.addFloatingPointArguments(boxed(statistics));
        return builder.build();
    }

    private static INDArray preprocess(INDArray image, Integer dataFormat, double... statistics) {
        return Nd4j.exec(preprocessOp(image, dataFormat, statistics))[0];
    }

    private static DynamicCustomOp encodeOp(INDArray features, double... epsilon) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("vlm_vision_encode")
                .addInputs(features);
        if (epsilon.length > 0)
            builder.addFloatingPointArguments(boxed(epsilon));
        return builder.build();
    }

    /** A multiple of 1/8 in [-2, 2], different for neighbouring positions on every axis. */
    private static double pixel(long a, long b, long c, long d) {
        return (((a * 31 + b * 17 + c * 7 + d * 5) % 33) - 16) / 8.0;
    }

    /** A rank 4 image of the given extents, filled from pixel() by logical index and cast to the type. */
    private static INDArray image(DataType type, long... shape) {
        INDArray image = Nd4j.zeros(DataType.DOUBLE, shape);
        long[] at = new long[4];
        for (at[0] = 0; at[0] < shape[0]; at[0]++)
            for (at[1] = 0; at[1] < shape[1]; at[1]++)
                for (at[2] = 0; at[2] < shape[2]; at[2]++)
                    for (at[3] = 0; at[3] < shape[3]; at[3]++)
                        image.putScalar(at, pixel(at[0], at[1], at[2], at[3]));
        return image.castTo(type);
    }

    /**
     * (x - mean) / std in double for every pixel, with the statistics of the pixel's channel in the layout's channel
     * axis (axis 1 for NCHW, axis 3 for NHWC), or the single given statistic for every channel when the arrays hold one.
     */
    private static INDArray reference(INDArray image, int dataFormat, double[] means, double[] stds) {
        long[] shape = image.shape();
        int channelAxis = dataFormat == NHWC ? 3 : 1;
        INDArray expected = Nd4j.zeros(DataType.DOUBLE, shape);
        long[] at = new long[4];
        for (at[0] = 0; at[0] < shape[0]; at[0]++)
            for (at[1] = 0; at[1] < shape[1]; at[1]++)
                for (at[2] = 0; at[2] < shape[2]; at[2]++)
                    for (at[3] = 0; at[3] < shape[3]; at[3]++) {
                        int channel = (int) at[channelAxis];
                        double mean = means.length == 1 ? means[0] : means[channel];
                        double std = stds.length == 1 ? stds[0] : stds[channel];
                        expected.putScalar(at, (image.getDouble(at) - mean) / std);
                    }
        return expected;
    }

    /** The average of three statistics exactly as the op forms it: the sum in double, divided by 3. */
    private static double average(double[] statistics) {
        return (statistics[0] + statistics[1] + statistics[2]) / 3.0;
    }

    /** Same shape and, in double, every element within eps (0.0 compares equal). */
    private static void assertSameValues(INDArray expected, INDArray actual, double eps, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        assertArrayEquals(expected.castTo(DataType.DOUBLE).dup('c').data().asDouble(),
                actual.castTo(DataType.DOUBLE).dup('c').data().asDouble(), eps, what + ": values");
    }

    // ------------------------------------------------------------------------------------------------------------
    // vlm_image_preprocess: NHWC
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNhwcImageIsNormalisedPerChannelAlongItsLastAxis(Nd4jBackend backend) {
        for (DataType type : FLOAT_TYPES) {
            // [batch, height, width, channels]
            INDArray image = image(type, 2, 3, 4, 3);
            INDArray actual = preprocess(image, NHWC, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0);
            assertEquals(type, actual.dataType(), "the output has the image's type");
            assertSameValues(reference(image, NHWC, MEANS, STDS), actual, 0.0, "NHWC " + type);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNchwImageStillGetsTheSamePerChannelNormalisation(Nd4jBackend backend) {
        for (DataType type : FLOAT_TYPES) {
            // [batch, channels, height, width]
            INDArray image = image(type, 2, 3, 4, 5);
            INDArray actual = preprocess(image, NCHW, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0);
            assertEquals(type, actual.dataType(), "the output has the image's type");
            assertSameValues(reference(image, NCHW, MEANS, STDS), actual, 0.0, "NCHW " + type);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNhwcResultIsTheNchwResultOfThePermutedImage(Nd4jBackend backend) {
        // the ImageNet default statistics, which no type represents exactly: both layouts must still round alike, the
        // same elementwise subtraction and division reached through a different channel axis
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            INDArray nhwc = Nd4j.rand(type, 2, 5, 4, 3);
            INDArray nchw = nhwc.permute(0, 3, 1, 2).dup('c');
            INDArray fromNhwc = preprocess(nhwc, NHWC);
            INDArray fromNchw = preprocess(nchw, NCHW);
            assertSameValues(fromNchw.permute(0, 2, 3, 1), fromNhwc, type == DataType.DOUBLE ? 1e-12 : 1e-6,
                    "default statistics, " + type);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTheLayoutNotTheExtentsDecidesWhichAxisHoldsTheChannels(Nd4jBackend backend) {
        double averageMean = average(MEANS);
        double averageStd = average(STDS);

        // [1, 5, 4, 3]: three channels in NHWC, five in NCHW
        INDArray lastAxisThree = image(DataType.DOUBLE, 1, 5, 4, 3);
        INDArray perChannel = preprocess(lastAxisThree, NHWC, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0);
        assertSameValues(reference(lastAxisThree, NHWC, MEANS, STDS), perChannel, 1e-12, "[1,5,4,3] as NHWC");
        INDArray averaged = preprocess(lastAxisThree, NCHW, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0);
        assertSameValues(reference(lastAxisThree, NCHW, new double[]{averageMean}, new double[]{averageStd}), averaged,
                1e-12, "[1,5,4,3] as NCHW");
        assertFalse(perChannel.equalsWithEps(averaged, 1e-3), "the two layouts must give different results here");

        // [1, 3, 4, 5]: five channels in NHWC (the average statistics), three in NCHW
        INDArray lastAxisFive = image(DataType.DOUBLE, 1, 3, 4, 5);
        INDArray fiveChannels = preprocess(lastAxisFive, NHWC, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0);
        assertSameValues(reference(lastAxisFive, NHWC, new double[]{averageMean}, new double[]{averageStd}),
                fiveChannels, 1e-12, "[1,3,4,5] as NHWC");
        INDArray threeChannels = preprocess(lastAxisFive, NCHW, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0);
        assertSameValues(reference(lastAxisFive, NCHW, MEANS, STDS), threeChannels, 1e-12, "[1,3,4,5] as NCHW");
        assertFalse(fiveChannels.equalsWithEps(threeChannels, 1e-3), "the two layouts must give different results here");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAnNhwcImageOfAnotherChannelCountUsesTheAverageStatistics(Nd4jBackend backend) {
        // the means 0.25, 0.5, 0.75 average 0.5 and the deviations 1, 2, 3 average 2, both exactly
        double[] means = {0.25, 0.5, 0.75};
        double[] stds = {1.0, 2.0, 3.0};
        for (DataType type : FLOAT_TYPES) {
            INDArray image = image(type, 2, 3, 2, 4);
            INDArray actual = preprocess(image, NHWC, 0.25, 0.5, 0.75, 1.0, 2.0, 3.0);
            assertSameValues(reference(image, NHWC, new double[]{average(means)}, new double[]{average(stds)}), actual,
                    0.0, "four channels last, " + type);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNhwcOutputKeepsTheInputsShapeAndLayout(Nd4jBackend backend) {
        INDArray image = image(DataType.FLOAT, 2, 3, 4, 3);
        INDArray actual = preprocess(image, NHWC, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0);
        // [batch, height, width, channels] in, the same out: nothing is transposed
        assertArrayEquals(new long[]{2, 3, 4, 3}, actual.shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNhwcInputThatIsNotCOrderedOrIsAViewOfNchwStorage(Nd4jBackend backend) {
        INDArray nhwc = image(DataType.DOUBLE, 2, 3, 4, 3);
        INDArray expected = reference(nhwc, NHWC, MEANS, STDS);

        assertSameValues(expected, preprocess(nhwc.dup('f'), NHWC, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0), 0.0,
                "F-ordered NHWC image");

        // the NHWC view of NCHW storage: what a caller holding a channels-first array passes without copying it
        INDArray nchwStorage = nhwc.permute(0, 3, 1, 2).dup('c');
        INDArray view = nchwStorage.permute(0, 2, 3, 1);
        assertSameValues(expected, preprocess(view, NHWC, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0), 0.0,
                "NHWC view of NCHW storage");
    }

    // ------------------------------------------------------------------------------------------------------------
    // vlm_image_preprocess: the data-format argument
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testWithoutTheArgumentTheImageIsNchwAsBefore(Nd4jBackend backend) {
        INDArray image = image(DataType.DOUBLE, 2, 3, 3, 2);
        INDArray expected = reference(image, NCHW, MEANS, STDS);
        assertSameValues(expected, preprocess(image, null, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0), 0.0, "argument absent");
        assertSameValues(expected, preprocess(image, NCHW, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0), 0.0, "argument 0");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testADataFormatOtherThanNchwAndNhwcIsRejected(Nd4jBackend backend) {
        INDArray image = image(DataType.DOUBLE, 1, 3, 2, 2);
        for (int dataFormat : new int[]{-1, 2, 3, 100}) {
            final int bad = dataFormat;
            assertThrows(RuntimeException.class, () -> preprocess(image, bad), "data format " + bad);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNhwcRejectsWhatIsNotRank4AndDeviationsThatDivideByZero(Nd4jBackend backend) {
        // the channel count is read at axis 3 of a rank 4 image only
        assertThrows(RuntimeException.class, () -> preprocess(Nd4j.rand(DataType.FLOAT, 4, 4, 3), NHWC));
        assertThrows(RuntimeException.class, () -> preprocess(Nd4j.rand(DataType.FLOAT, 1, 4, 4, 3, 2), NHWC));
        // three channels last divide by each deviation
        assertThrows(RuntimeException.class,
                () -> preprocess(Nd4j.rand(DataType.FLOAT, 1, 2, 2, 3), NHWC, 0.5, 0.5, 0.5, 1.0, 0.0, 1.0));
        // any other channel count divides by their average
        assertThrows(RuntimeException.class,
                () -> preprocess(Nd4j.rand(DataType.FLOAT, 1, 2, 2, 2), NHWC, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0));
    }

    // ------------------------------------------------------------------------------------------------------------
    // vlm_vision_encode: no layout, the last axis
    // ------------------------------------------------------------------------------------------------------------

    /** (x - mean) / sqrt(variance + epsilon) over the last axis, the variance of the population, in double. */
    private static INDArray layerNormLastAxis(INDArray x, double epsilon) {
        long[] shape = x.shape();
        long last = shape[shape.length - 1];
        long rows = x.length() / last;
        INDArray flat = x.dup('c').reshape('c', rows, last);
        INDArray out = Nd4j.zeros(DataType.DOUBLE, rows, last);
        for (long r = 0; r < rows; r++) {
            double mean = 0.0;
            for (long c = 0; c < last; c++)
                mean += flat.getDouble(r, c);
            mean /= last;
            double variance = 0.0;
            for (long c = 0; c < last; c++) {
                double centered = flat.getDouble(r, c) - mean;
                variance += centered * centered;
            }
            variance /= last;
            double scale = 1.0 / Math.sqrt(variance + epsilon);
            for (long c = 0; c < last; c++)
                out.putScalar(new long[]{r, c}, (flat.getDouble(r, c) - mean) * scale);
        }
        return out.reshape('c', shape);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testVisionEncodeNormalisesTheLastAxisOfAnImageInEitherLayout(Nd4jBackend backend) {
        INDArray nhwc = Nd4j.randn(DataType.DOUBLE, 2, 4, 5, 3).mul(3.0).add(1.5);
        INDArray nchw = nhwc.permute(0, 3, 1, 2).dup('c');

        INDArray fromNhwc = Nd4j.exec(encodeOp(nhwc))[0];
        INDArray fromNchw = Nd4j.exec(encodeOp(nchw))[0];
        assertArrayEquals(nhwc.shape(), fromNhwc.shape(), "the output has the input's shape");
        assertArrayEquals(nchw.shape(), fromNchw.shape(), "the output has the input's shape");

        // NHWC: the last axis is the channels, so every pixel's channel vector is normalized
        assertSameValues(layerNormLastAxis(nhwc, 1e-5), fromNhwc, 1e-9, "NHWC image");
        // NCHW: the last axis is the width, so every row of every channel is normalized
        assertSameValues(layerNormLastAxis(nchw, 1e-5), fromNchw, 1e-9, "NCHW image");
        // the same pixels, the two layouts normalise different axes
        assertFalse(fromNhwc.equalsWithEps(fromNchw.permute(0, 2, 3, 1), 1e-3),
                "an NHWC and an NCHW image of the same pixels are normalised along different axes");
        // the documented way to normalise the channels of an NCHW image: permute it to NHWC first
        assertSameValues(fromNhwc, Nd4j.exec(encodeOp(nchw.permute(0, 2, 3, 1)))[0], 1e-9,
                "NCHW image permuted to NHWC");
    }
}
