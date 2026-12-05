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
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Pins the input validation of vlm_multimodal_fusion, vlm_image_preprocess and vlm_vision_encode (vlm_ops.cpp).
 *
 * vlm_multimodal_fusion concatenates the language features after the vision features (fusion type 0), or adds (1) or
 * multiplies (2) them with the language features broadcasting onto the vision features' shape. The concatenation copies
 * each input's whole length into slices sized from the OUTPUT, so it wrote past the end of the output when the
 * batch or feature extents of the two inputs differed, when a fusion type other than 0, 1 and 2 made the body
 * concatenate into the shape the shape function allocated for an add (the vision features' own), and when an input was
 * of a floating type other than the output's (every input is read as one element type). vlm_image_preprocess indexes
 * channels at axis 1 of a rank 4 image and broadcasts [1, 3, 1, 1] statistics over it, and vlm_vision_encode
 * normalizes over the last axis: a scalar has none.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class VlmFusionPreprocessContractTest extends BaseNd4jTestWithBackends {

    /** The values 1, 2, 3, ... in C order, of the given type. */
    private static INDArray counting(DataType type, long... shape) {
        long length = 1;
        for (long extent : shape)
            length *= extent;
        // double bounds: the integer-argument overload is linspace(dtype, lower, num, step)
        return Nd4j.linspace(DataType.DOUBLE, 1.0, 1.0, length).reshape('c', shape).castTo(type);
    }

    private static INDArray fuse(INDArray vision, INDArray language, int fusionType) {
        return Nd4j.exec(DynamicCustomOp.builder("vlm_multimodal_fusion")
                .addInputs(vision, language)
                .addIntegerArguments(fusionType)
                .build())[0];
    }

    /** Same shape and, in double, every element within eps (at least 1e-12: the exact cases compare identical values). */
    private static void assertSameValues(INDArray expected, INDArray actual, double eps, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        assertTrue(expected.castTo(DataType.DOUBLE).equalsWithEps(actual.castTo(DataType.DOUBLE), Math.max(eps, 1e-12)),
                what + ": values differ\nexpected=" + expected + "\nactual=" + actual);
    }

    // ------------------------------------------------------------------------------------------------------------
    // vlm_multimodal_fusion: concatenation
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConcatenationAppendsTheLanguageTokensAfterTheVisionTokens(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            INDArray vision = counting(type, 2, 3, 4);
            INDArray language = counting(type, 2, 5, 4).mul(10);
            INDArray expected = Nd4j.concat(1, vision, language);

            INDArray actual = fuse(vision, language, 0);
            assertEquals(type, actual.dataType(), "the output has the vision features' type");
            assertSameValues(expected, actual, 0.0, "concatenation of " + type);
            // the default fusion type is the concatenation
            INDArray byDefault = Nd4j.exec(DynamicCustomOp.builder("vlm_multimodal_fusion")
                    .addInputs(vision, language)
                    .build())[0];
            assertSameValues(expected, byDefault, 0.0, "default fusion type of " + type);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConcatenationOfInputsOfAnotherFloatingTypeThanTheOutputs(Nd4jBackend backend) {
        // the output has the vision features' type; the language features are converted to it (every value used is
        // representable in both types, so the conversion is exact)
        INDArray visionD = counting(DataType.DOUBLE, 2, 3, 4);
        INDArray languageF = counting(DataType.FLOAT, 2, 2, 4).mul(0.5);
        INDArray expectedD = Nd4j.concat(1, visionD, languageF.castTo(DataType.DOUBLE));
        INDArray actualD = fuse(visionD, languageF, 0);
        assertEquals(DataType.DOUBLE, actualD.dataType());
        assertSameValues(expectedD, actualD, 0.0, "DOUBLE vision, FLOAT language");

        INDArray visionF = counting(DataType.FLOAT, 2, 3, 4).mul(0.25);
        INDArray languageD = counting(DataType.DOUBLE, 2, 2, 4);
        INDArray expectedF = Nd4j.concat(1, visionF, languageD.castTo(DataType.FLOAT));
        INDArray actualF = fuse(visionF, languageD, 0);
        assertEquals(DataType.FLOAT, actualF.dataType());
        assertSameValues(expectedF, actualF, 0.0, "FLOAT vision, DOUBLE language");

        INDArray visionH = counting(DataType.HALF, 1, 2, 3);
        INDArray languageF2 = counting(DataType.FLOAT, 1, 3, 3);
        INDArray expectedH = Nd4j.concat(1, visionH, languageF2.castTo(DataType.HALF));
        INDArray actualH = fuse(visionH, languageF2, 0);
        assertEquals(DataType.HALF, actualH.dataType());
        assertSameValues(expectedH, actualH, 0.0, "HALF vision, FLOAT language");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConcatenationRejectsInputsThatDisagreeOnBatchFeaturesOrRank(Nd4jBackend backend) {
        INDArray vision = Nd4j.rand(DataType.FLOAT, 2, 3, 4);
        // a batch of another size
        assertThrows(RuntimeException.class, () -> fuse(vision, Nd4j.rand(DataType.FLOAT, 3, 5, 4), 0));
        // a feature size larger and smaller than the output's: the language features' length overran the output
        assertThrows(RuntimeException.class, () -> fuse(vision, Nd4j.rand(DataType.FLOAT, 2, 5, 8), 0));
        assertThrows(RuntimeException.class, () -> fuse(vision, Nd4j.rand(DataType.FLOAT, 2, 5, 2), 0));
        // a rank other than 3 for either input (the shape function read extent 2 of a lower-rank input)
        assertThrows(RuntimeException.class, () -> fuse(vision, Nd4j.rand(DataType.FLOAT, 5, 4), 0));
        assertThrows(RuntimeException.class, () -> fuse(Nd4j.rand(DataType.FLOAT, 3, 4), vision, 0));
        assertThrows(RuntimeException.class, () -> fuse(vision, Nd4j.rand(DataType.FLOAT, 1, 2, 5, 4), 0));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAFusionTypeThatSelectsNoProgramIsRejected(Nd4jBackend backend) {
        INDArray vision = Nd4j.rand(DataType.FLOAT, 2, 3, 4);
        INDArray language = Nd4j.rand(DataType.FLOAT, 2, 5, 4);
        // the body concatenated for these while the shape function allocated the vision features' shape
        for (int fusionType : new int[]{3, 7, -1})
            assertThrows(RuntimeException.class, () -> fuse(vision, language, fusionType),
                    "fusion type " + fusionType);
    }

    // ------------------------------------------------------------------------------------------------------------
    // vlm_multimodal_fusion: add and multiply
    // ------------------------------------------------------------------------------------------------------------

    /** vision (op) language with the language features broadcasting onto the vision features' shape, in double. */
    private static INDArray broadcastReference(INDArray vision, INDArray language, boolean multiply) {
        long[] visionShape = vision.shape();
        long[] languageShape = language.shape();
        INDArray out = Nd4j.zeros(DataType.DOUBLE, visionShape);
        long[] coords = new long[visionShape.length];
        for (long i = 0; i < vision.length(); i++) {
            long rest = i;
            for (int d = visionShape.length - 1; d >= 0; d--) {
                coords[d] = rest % visionShape[d];
                rest /= visionShape[d];
            }
            long[] languageCoords = new long[languageShape.length];
            for (int j = 1; j <= languageShape.length; j++)
                languageCoords[languageShape.length - j] =
                        languageShape[languageShape.length - j] == 1 ? 0 : coords[visionShape.length - j];
            double a = vision.getDouble(coords);
            double b = language.getDouble(languageCoords);
            out.putScalar(coords, multiply ? a * b : a + b);
        }
        return out;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAddAndMultiplyBroadcastTheLanguageFeaturesOntoTheVisionShape(Nd4jBackend backend) {
        INDArray vision = Nd4j.randn(DataType.DOUBLE, 2, 3, 4);
        long[][] languageShapes = {{2, 3, 4}, {1, 1, 4}, {2, 1, 4}, {3, 4}, {4}};
        for (long[] languageShape : languageShapes) {
            INDArray language = Nd4j.randn(DataType.DOUBLE, languageShape);
            for (int fusionType : new int[]{1, 2}) {
                INDArray expected = broadcastReference(vision, language, fusionType == 2);
                INDArray actual = fuse(vision, language, fusionType);
                assertSameValues(expected, actual, 1e-12,
                        (fusionType == 1 ? "add" : "multiply") + " of a language shape "
                                + Arrays.toString(languageShape));
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAddAndMultiplyRejectALanguageShapeThatDoesNotBroadcastOntoTheVisionShape(Nd4jBackend backend) {
        INDArray vision = Nd4j.rand(DataType.FLOAT, 2, 3, 4);
        for (int fusionType : new int[]{1, 2}) {
            final int type = fusionType;
            // an extent that is neither the vision features' nor 1
            assertThrows(RuntimeException.class, () -> fuse(vision, Nd4j.rand(DataType.FLOAT, 2, 3, 5), type));
            assertThrows(RuntimeException.class, () -> fuse(vision, Nd4j.rand(DataType.FLOAT, 3, 3, 4), type));
            // a higher rank than the vision features
            assertThrows(RuntimeException.class, () -> fuse(vision, Nd4j.rand(DataType.FLOAT, 1, 2, 3, 4), type));
            // a result larger than the output (vision extent 1, language extent 3)
            assertThrows(RuntimeException.class,
                    () -> fuse(Nd4j.rand(DataType.FLOAT, 2, 1, 4), Nd4j.rand(DataType.FLOAT, 2, 3, 4), type));
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // vlm_image_preprocess
    // ------------------------------------------------------------------------------------------------------------

    /** The boxed list the builder takes: addFloatingPointArguments has overloads for Double... and List&lt;Double&gt; only. */
    private static List<Double> boxed(double... values) {
        List<Double> boxed = new ArrayList<>(values.length);
        for (double value : values)
            boxed.add(value);
        return boxed;
    }

    private static DynamicCustomOp preprocessOp(INDArray image, double... statistics) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("vlm_image_preprocess")
                .addInputs(image);
        if (statistics.length > 0)
            builder.addFloatingPointArguments(boxed(statistics));
        return builder.build();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testImagePreprocessNormalisesEachChannelOfAThreeChannelImage(Nd4jBackend backend) {
        INDArray image = Nd4j.randn(DataType.DOUBLE, 2, 3, 2, 2);
        double[] means = {0.5, 0.25, 0.125};
        double[] stds = {2.0, 4.0, 8.0};
        INDArray expected = Nd4j.zeros(DataType.DOUBLE, 2, 3, 2, 2);
        for (long b = 0; b < 2; b++)
            for (long c = 0; c < 3; c++)
                for (long h = 0; h < 2; h++)
                    for (long w = 0; w < 2; w++)
                        expected.putScalar(new long[]{b, c, h, w},
                                (image.getDouble(b, c, h, w) - means[(int) c]) / stds[(int) c]);

        INDArray actual = Nd4j.exec(preprocessOp(image, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0))[0];
        assertSameValues(expected, actual, 1e-12, "per-channel normalization");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testImagePreprocessOfAnotherChannelCountUsesTheAverageStatistics(Nd4jBackend backend) {
        INDArray image = Nd4j.randn(DataType.DOUBLE, 1, 2, 2, 2);
        // the mean of (0.1, 0.2, 0.3) is 0.2, the mean of (1, 2, 3) is 2
        INDArray expected = image.sub(0.2).div(2.0);
        INDArray actual = Nd4j.exec(preprocessOp(image, 0.1, 0.2, 0.3, 1.0, 2.0, 3.0))[0];
        assertSameValues(expected, actual, 1e-12, "generic normalization");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testImagePreprocessRejectsAnInputThatIsNotRank4(Nd4jBackend backend) {
        // the channel count was read at axis 1 whatever the rank, and the [1, 3, 1, 1] statistics only broadcast over
        // a rank 4 array
        assertThrows(RuntimeException.class, () -> Nd4j.exec(preprocessOp(Nd4j.rand(DataType.FLOAT, 3, 4, 4))));
        assertThrows(RuntimeException.class, () -> Nd4j.exec(preprocessOp(Nd4j.rand(DataType.FLOAT, 4, 4))));
        assertThrows(RuntimeException.class, () -> Nd4j.exec(preprocessOp(Nd4j.rand(DataType.FLOAT, 1, 3, 4, 4, 2))));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testImagePreprocessRejectsADeviationThatDividesByZero(Nd4jBackend backend) {
        // three channels divide by each deviation
        assertThrows(RuntimeException.class, () -> Nd4j.exec(
                preprocessOp(Nd4j.rand(DataType.FLOAT, 1, 3, 2, 2), 0.5, 0.5, 0.5, 1.0, 0.0, 1.0)));
        // any other channel count divides by their mean
        assertThrows(RuntimeException.class, () -> Nd4j.exec(
                preprocessOp(Nd4j.rand(DataType.FLOAT, 1, 2, 2, 2), 0.5, 0.5, 0.5, 0.0, 0.0, 0.0)));
    }

    // ------------------------------------------------------------------------------------------------------------
    // vlm_vision_encode
    // ------------------------------------------------------------------------------------------------------------

    private static DynamicCustomOp encodeOp(INDArray features, double... epsilon) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("vlm_vision_encode")
                .addInputs(features);
        if (epsilon.length > 0)
            builder.addFloatingPointArguments(boxed(epsilon));
        return builder.build();
    }

    /** (x - mean) / sqrt(variance + epsilon) over the last axis, the variance of the population, in double. */
    private static INDArray layerNormReference(INDArray x, double epsilon) {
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
    public void testVisionEncodeNormalisesTheLastAxis(Nd4jBackend backend) {
        for (long[] shape : new long[][]{{3, 8}, {2, 3, 8}}) {
            INDArray features = Nd4j.randn(DataType.DOUBLE, shape).mul(3.0).add(1.5);
            assertSameValues(layerNormReference(features, 1e-5), Nd4j.exec(encodeOp(features))[0], 1e-9,
                    "default epsilon, shape " + Arrays.toString(shape));
            assertSameValues(layerNormReference(features, 0.25), Nd4j.exec(encodeOp(features, 0.25))[0], 1e-9,
                    "epsilon 0.25, shape " + Arrays.toString(shape));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testVisionEncodeRejectsAScalarAndANegativeEpsilon(Nd4jBackend backend) {
        // a scalar has no last axis to normalize over
        assertThrows(RuntimeException.class, () -> Nd4j.exec(encodeOp(Nd4j.scalar(DataType.DOUBLE, 3.0))));
        // var + eps may go negative: the square root would be NaN
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(encodeOp(Nd4j.rand(DataType.FLOAT, 2, 8), -1.0e-3)));
    }
}
