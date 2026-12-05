/*
 *  ******************************************************************************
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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.eclipse.deeplearning4j.nd4j.linalg.ops.NmsReference.Variant;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * non_max_suppression, non_max_suppression_v3 and non_max_suppression_overlaps produce a
 * runtime-sized index vector.
 *
 * The shape function returns the capacity {@code C = min(maxOut, N)} as an INT32 vector and
 * reads no box or score values. The op writes the selected count on the device, then
 * narrows its output to {@code [count]} (an empty INT32 vector when nothing is selected).
 * The narrowed shape is published to the Java output array, so the array returned by
 * {@code Nd4j.exec} and the array the caller supplied both have the selected length.
 *
 * Every case is checked against {@link NmsReference}. Coordinates and scores sit on grids
 * that are exact in every float dtype, and generated boxes keep their IoU away from the
 * threshold by a per-dtype margin, so a mismatch is a selection bug rather than rounding.
 */
public class NonMaxSuppressionRuntimeCountTest {

    enum FloatType {
        DOUBLE(DataType.DOUBLE, 1e-6),
        FLOAT(DataType.FLOAT, 1e-3),
        HALF(DataType.HALF, 0.02),
        BFLOAT16(DataType.BFLOAT16, 0.06);

        final DataType dataType;
        /** Distance kept between every generated IoU and the IoU threshold. */
        final double iouMargin;

        FloatType(DataType dataType, double iouMargin) {
            this.dataType = dataType;
            this.iouMargin = iouMargin;
        }
    }

    /** How maxOut and the thresholds reach the op. */
    enum ArgForm {
        /** maxOut as an integer argument, thresholds as floating arguments. */
        SCALAR_ARGS,
        /** maxOut as an INT32 scalar, thresholds as FLOAT scalars (inputs 2, 3 and 4). */
        TENSORS_INT32,
        /** maxOut as an INT64 scalar, thresholds as DOUBLE scalars (inputs 2, 3 and 4). */
        TENSORS_INT64
    }

    static Stream<Arguments> variantsTypesForms() {
        List<Arguments> args = new ArrayList<>();
        for (Variant v : Variant.values())
            for (FloatType t : FloatType.values())
                for (ArgForm f : ArgForm.values())
                    args.add(Arguments.of(v, t, f));
        return args.stream();
    }

    static Stream<Arguments> variantsAndTypes() {
        List<Arguments> args = new ArrayList<>();
        for (Variant v : Variant.values())
            for (FloatType t : FloatType.values())
                args.add(Arguments.of(v, t));
        return args.stream();
    }

    // ---------------------------------------------------------------------------------
    // Random cases against the reference
    // ---------------------------------------------------------------------------------

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("variantsTypesForms")
    void randomCasesMatchReference(Variant variant, FloatType type, ArgForm form) {
        int[] sizes = {1, 2, 7, 33, 120};
        double[] iouThresholds = {0.25, 0.5, 0.75};
        for (int seed = 0; seed < 4; seed++) {
            for (int n : sizes) {
                for (double iouThreshold : iouThresholds) {
                    Random rng = new Random(1_000_003L * seed + 31L * n + (long) (iouThreshold * 100));
                    double[][] boxes = NmsReference.randomBoxes(rng, n, 8, iouThreshold, type.iouMargin);
                    double[][] data = variant == Variant.OVERLAPS
                            ? NmsReference.randomOverlaps(rng, n, iouThreshold)
                            : boxes;
                    // Scores j/128 and score thresholds (2m+1)/256 never tie and are exact in BFLOAT16.
                    double[] scores = NmsReference.distinctScores(rng, n, 128);
                    double scoreThreshold = (2 * rng.nextInt(64) + 1) / 256.0;
                    int maxOut = pickMaxOut(rng, n);
                    String label = variant + " " + type + " " + form + " seed=" + seed + " n=" + n
                            + " iou=" + iouThreshold + " score=" + scoreThreshold + " maxOut=" + maxOut;
                    checkAgainstReference(variant, type.dataType, form, data, scores, maxOut,
                            iouThreshold, scoreThreshold, label);
                }
            }
        }
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("variantsAndTypes")
    void tiedScoresVisitLowerIndexFirst(Variant variant, FloatType type) {
        for (int seed = 0; seed < 6; seed++) {
            Random rng = new Random(77L + seed);
            int n = 40 + rng.nextInt(60);
            double iouThreshold = 0.5;
            double[][] boxes = NmsReference.randomBoxes(rng, n, 6, iouThreshold, type.iouMargin);
            double[][] data = variant == Variant.OVERLAPS ? NmsReference.randomOverlaps(rng, n, iouThreshold) : boxes;
            double[] scores = NmsReference.tiedScores(rng, n, 4);
            checkAgainstReference(variant, type.dataType, ArgForm.SCALAR_ARGS, data, scores, n,
                    iouThreshold, -1.0, variant + " " + type + " tied seed=" + seed);
        }
    }

    /**
     * Enough boxes that the CUDA ranking spans many blocks and the greedy select walks a long
     * candidate list. HALF coordinates stay exact on a 40-unit field; BFLOAT16 uses the
     * tied-score test above.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(value = FloatType.class, names = {"DOUBLE", "FLOAT", "HALF"})
    void manyBoxesMatchReference(FloatType type) {
        for (Variant variant : Variant.values()) {
            Random rng = new Random(4242L + variant.ordinal());
            int n = 1500;
            double iouThreshold = 0.4;
            double[][] boxes = NmsReference.randomBoxes(rng, n, 40, iouThreshold, type.iouMargin);
            double[][] data = variant == Variant.OVERLAPS ? NmsReference.randomOverlaps(rng, n, iouThreshold) : boxes;
            // Mostly tied scores at HALF precision exercise the index tie-break at scale.
            double[] scores = type == FloatType.HALF
                    ? NmsReference.tiedScores(rng, n, 64)
                    : NmsReference.distinctScores(rng, n, 1 << 16);
            checkAgainstReference(variant, type.dataType, ArgForm.SCALAR_ARGS, data, scores, n,
                    iouThreshold, 0.1, variant + " " + type + " n=" + n + " unlimited");
            checkAgainstReference(variant, type.dataType, ArgForm.TENSORS_INT32, data, scores, 37,
                    iouThreshold, 0.1, variant + " " + type + " n=" + n + " maxOut=37");
        }
    }

    /**
     * More boxes than the CUDA ranking grid has threads (image_suppress_scores defaults to 128
     * blocks of 128), so every thread ranks several boxes. Boxes come in identical pairs on a
     * diagonal: the pair member visited first suppresses the other, and pairs never overlap.
     * Integer coordinates and k/256 scores are exact in FLOAT and DOUBLE; most scores tie, and
     * the score threshold drops about a quarter of the boxes, so candidates and non-candidates
     * both rank at every index. The overlaps form is left out: its N x N matrix would not fit,
     * and it shares the ranking kernel.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(value = FloatType.class, names = {"DOUBLE", "FLOAT"})
    void moreBoxesThanRankingThreadsMatchReference(FloatType type) {
        int n = 20_000;
        double[][] boxes = new double[n][];
        for (int i = 0; i < n; i++) {
            int pair = i / 2;
            boxes[i] = new double[]{2 * pair, 2 * pair, 2 * pair + 1, 2 * pair + 1};
        }
        for (Variant variant : new Variant[]{Variant.V2, Variant.V3}) {
            double[] scores = NmsReference.tiedScores(new Random(9001L + variant.ordinal()), n, 256);
            checkAgainstReference(variant, type.dataType, ArgForm.SCALAR_ARGS, boxes, scores, n,
                    0.5, 0.25, variant + " " + type + " n=" + n + " unlimited");
            checkAgainstReference(variant, type.dataType, ArgForm.TENSORS_INT64, boxes, scores, 300,
                    0.5, 0.25, variant + " " + type + " n=" + n + " maxOut=300");
        }
    }

    // ---------------------------------------------------------------------------------
    // Capacity and runtime count
    // ---------------------------------------------------------------------------------

    @ParameterizedTest(name = "{0}")
    @EnumSource(Variant.class)
    void shapeFunctionReturnsCapacityWithoutReadingScores(Variant variant) {
        int n = 9;
        double[][] boxes = separatedBoxes(n);
        double[][] data = variant == Variant.OVERLAPS ? NmsReference.iouMatrix(boxes) : boxes;
        double[] noneAboveThreshold = new double[n];
        Arrays.fill(noneAboveThreshold, 0.125);

        for (int maxOut : new int[]{0, 1, 4, 9, 50}) {
            DynamicCustomOp op = buildOp(variant, NmsReference.matrix(data, data[0].length, DataType.FLOAT),
                    NmsReference.vector(noneAboveThreshold, DataType.FLOAT), maxOut, 0.5, 0.5, ArgForm.SCALAR_ARGS);
            List<DataBuffer> shapes = Nd4j.getExecutioner().calculateOutputShape(op);
            assertEquals(1, shapes.size(), variant + ": one output");
            long[] shapeInfo = shapes.get(0).asLong();
            int capacity = Math.min(maxOut, n);
            assertEquals(DataType.INT, Shape.dataType(shapeInfo), variant + ": capacity dtype");
            assertArrayEquals(new long[]{capacity}, Shape.shape(shapeInfo),
                    variant + " maxOut=" + maxOut + ": the shape function must return min(maxOut, N), "
                            + "not a count computed from the scores");
            assertEquals(capacity == 0, Shape.isEmpty(shapeInfo), variant + " maxOut=" + maxOut + ": emptiness");

            INDArray out = Nd4j.exec(op)[0];
            assertSelection(new int[0], out, variant + " maxOut=" + maxOut + ": no score passes the threshold");
        }
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Variant.class)
    void countIsBelowCapacityAndPublishedToCallerOutput(Variant variant) {
        // Six boxes: 0/1 overlap heavily, 2/3 overlap heavily, 4 and 5 stand alone.
        double[][] boxes = {
                {0, 0, 1, 1}, {0, 0, 1, 0.9375},
                {4, 4, 5, 5}, {4.0625, 4, 5, 5},
                {8, 8, 9, 9}, {12, 12, 13, 13}};
        double[] scores = {0.875, 0.75, 0.625, 0.5, 0.375, 0.25};
        double[][] data = variant == Variant.OVERLAPS ? NmsReference.iouMatrix(boxes) : boxes;
        int[] expected = NmsReference.select(variant, data, scores, 6, 0.5, 0.0);
        assertArrayEquals(new int[]{0, 2, 4, 5}, expected, "reference sanity");

        INDArray callerOut = Nd4j.create(DataType.INT, 6);
        DynamicCustomOp op = buildOp(variant, NmsReference.matrix(data, data[0].length, DataType.FLOAT),
                NmsReference.vector(scores, DataType.FLOAT), 6, 0.5, 0.0, ArgForm.SCALAR_ARGS);
        op.addOutputArgument(callerOut);
        INDArray returned = Nd4j.exec(op)[0];

        assertSelection(expected, returned, variant + ": returned output");
        assertSelection(expected, callerOut, variant + ": the caller's output array must carry the narrowed shape");
        assertSelection(expected, op.getOutputArgument(0), variant + ": the op's output argument");
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Variant.class)
    void opContextPathPublishesCount(Variant variant) {
        double[][] boxes = {{0, 0, 2, 2}, {0, 0, 2, 1.875}, {3, 3, 4, 4}};
        double[] scores = {0.5, 0.75, 0.25};
        double[][] data = variant == Variant.OVERLAPS ? NmsReference.iouMatrix(boxes) : boxes;
        int[] expected = NmsReference.select(variant, data, scores, 3, 0.5, 0.0);
        assertArrayEquals(new int[]{1, 2}, expected, "reference sanity");

        DynamicCustomOp op = variant.newOp();
        INDArray out = Nd4j.create(DataType.INT, 3);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.setInputArrays(NmsReference.matrix(data, data[0].length, DataType.FLOAT),
                    NmsReference.vector(scores, DataType.FLOAT));
            ctx.setOutputArrays(out);
            ctx.setIArguments(3L);
            ctx.setTArguments(0.5, 0.0);
            INDArray[] result = Nd4j.getExecutioner().exec(op, ctx);
            assertSelection(expected, result[0], variant + ": OpContext result");
            assertSelection(expected, out, variant + ": OpContext caller output");
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Variant.class)
    void countVariesAcrossCallsWithSameShapes(Variant variant) {
        int n = 8;
        double[][] boxes = separatedBoxes(n);
        double[][] data = variant == Variant.OVERLAPS ? NmsReference.iouMatrix(boxes) : boxes;
        INDArray dataArr = NmsReference.matrix(data, data[0].length, DataType.FLOAT);
        // Each step raises a different number of scores above the threshold, including none and all.
        int[] passing = {3, 0, 8, 1, 5, 0, 7};
        for (int step = 0; step < passing.length; step++) {
            double[] scores = new double[n];
            for (int i = 0; i < n; i++)
                scores[i] = i < passing[step] ? (16 - i) / 32.0 : 0.0625;
            int[] expected = NmsReference.select(variant, data, scores, n, 0.5, 0.25);
            assertEquals(passing[step], expected.length, "reference sanity");
            INDArray out = Nd4j.exec(buildOp(variant, dataArr, NmsReference.vector(scores, DataType.FLOAT),
                    n, 0.5, 0.25, ArgForm.TENSORS_INT32))[0];
            assertSelection(expected, out, variant + " step " + step);
        }
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Variant.class)
    void emptyInputGivesEmptyOutput(Variant variant) {
        int cols = variant == Variant.OVERLAPS ? 0 : 4;
        INDArray data = variant == Variant.OVERLAPS ? Nd4j.create(DataType.FLOAT, 0, 0) : Nd4j.create(DataType.FLOAT, 0, cols);
        INDArray out = Nd4j.exec(buildOp(variant, data, Nd4j.create(DataType.FLOAT, 0), 5, 0.5, 0.0,
                ArgForm.SCALAR_ARGS))[0];
        assertSelection(new int[0], out, variant + ": no boxes");
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Variant.class)
    void maxOutLimitsSelection(Variant variant) {
        int n = 10;
        double[][] boxes = separatedBoxes(n);
        double[][] data = variant == Variant.OVERLAPS ? NmsReference.iouMatrix(boxes) : boxes;
        double[] scores = new double[n];
        for (int i = 0; i < n; i++)
            scores[i] = (i + 1) / 16.0;
        for (int maxOut : new int[]{1, 3, 10, 25}) {
            int[] expected = NmsReference.select(variant, data, scores, maxOut, 0.5, 0.0);
            assertEquals(Math.min(maxOut, n), expected.length, "reference sanity");
            for (ArgForm form : ArgForm.values()) {
                INDArray out = Nd4j.exec(buildOp(variant, NmsReference.matrix(data, data[0].length, DataType.FLOAT),
                        NmsReference.vector(scores, DataType.FLOAT), maxOut, 0.5, 0.0, form))[0];
                assertSelection(expected, out, variant + " " + form + " maxOut=" + maxOut);
            }
        }
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Variant.class)
    void outputMustBeExactlyCapacity(Variant variant) {
        int n = 5;
        double[][] boxes = separatedBoxes(n);
        double[][] data = variant == Variant.OVERLAPS ? NmsReference.iouMatrix(boxes) : boxes;
        double[] scores = {0.5, 0.25, 0.75, 0.125, 0.625};
        for (int length : new int[]{n - 1, n + 1}) {
            DynamicCustomOp op = buildOp(variant, NmsReference.matrix(data, data[0].length, DataType.FLOAT),
                    NmsReference.vector(scores, DataType.FLOAT), n, 0.5, 0.0, ArgForm.SCALAR_ARGS);
            op.addOutputArgument(Nd4j.create(DataType.INT, length));
            assertThrows(RuntimeException.class, () -> Nd4j.exec(op),
                    variant + ": an output of length " + length + " instead of the capacity " + n + " must be rejected");
        }
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Variant.class)
    void mismatchedBoxAndScoreDtypesAreRejected(Variant variant) {
        int n = 4;
        double[][] boxes = separatedBoxes(n);
        double[][] data = variant == Variant.OVERLAPS ? NmsReference.iouMatrix(boxes) : boxes;
        DynamicCustomOp op = buildOp(variant, NmsReference.matrix(data, data[0].length, DataType.FLOAT),
                NmsReference.vector(new double[]{0.5, 0.25, 0.75, 0.125}, DataType.DOUBLE), n, 0.5, 0.0,
                ArgForm.SCALAR_ARGS);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(op),
                variant + ": boxes and scores of different dtypes must be rejected");
    }

    // ---------------------------------------------------------------------------------
    // Exact boundaries
    // ---------------------------------------------------------------------------------

    /** Score exactly at the threshold: kept by non_max_suppression, dropped by v3 and overlaps. */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("variantsAndTypes")
    void scoreEqualToThreshold(Variant variant, FloatType type) {
        double[][] boxes = separatedBoxes(3);
        double[][] data = variant == Variant.OVERLAPS ? NmsReference.iouMatrix(boxes) : boxes;
        double[] scores = {0.25, 0.5, 0.75};
        int[] expected = variant == Variant.V2 ? new int[]{2, 1} : new int[]{2};
        assertArrayEquals(expected, NmsReference.select(variant, data, scores, 3, 0.5, 0.5), "reference sanity");
        for (ArgForm form : ArgForm.values()) {
            INDArray out = Nd4j.exec(buildOp(variant, NmsReference.matrix(data, data[0].length, type.dataType),
                    NmsReference.vector(scores, type.dataType), 3, 0.5, 0.5, form))[0];
            assertSelection(expected, out, variant + " " + type + " " + form);
        }
    }

    /** IoU exactly at the threshold: kept by non_max_suppression, suppressed by v3 and overlaps. */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("variantsAndTypes")
    void iouEqualToThreshold(Variant variant, FloatType type) {
        // IoU(a, b) = 1 / (1 + 2 - 1) = 0.5 exactly.
        double[][] boxes = {{0, 0, 1, 1}, {0, 0, 1, 2}};
        assertEquals(0.5, NmsReference.iou(boxes[0], boxes[1]), 0.0);
        double[][] data = variant == Variant.OVERLAPS ? NmsReference.iouMatrix(boxes) : boxes;
        double[] scores = {0.75, 0.5};
        int[] expected = variant == Variant.V2 ? new int[]{0, 1} : new int[]{0};
        assertArrayEquals(expected, NmsReference.select(variant, data, scores, 2, 0.5, 0.0), "reference sanity");
        INDArray out = Nd4j.exec(buildOp(variant, NmsReference.matrix(data, data[0].length, type.dataType),
                NmsReference.vector(scores, type.dataType), 2, 0.5, 0.0, ArgForm.TENSORS_INT32))[0];
        assertSelection(expected, out, variant + " " + type);
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("variantsAndTypes")
    void nanScoresAreNeverSelected(Variant variant, FloatType type) {
        double[][] boxes = separatedBoxes(6);
        double[][] data = variant == Variant.OVERLAPS ? NmsReference.iouMatrix(boxes) : boxes;
        double[] scores = {Double.NaN, 0.25, Double.NaN, 0.75, 0.5, Double.NaN};
        int[] expected = {3, 4, 1};
        assertArrayEquals(expected, NmsReference.select(variant, data, scores, 6, 0.5, -1.0), "reference sanity");
        INDArray out = Nd4j.exec(buildOp(variant, NmsReference.matrix(data, data[0].length, type.dataType),
                NmsReference.vector(scores, type.dataType), 6, 0.5, -1.0, ArgForm.SCALAR_ARGS))[0];
        assertSelection(expected, out, variant + " " + type + ": NaN scores must be dropped, wherever they sit");

        double[] allNan = new double[6];
        Arrays.fill(allNan, Double.NaN);
        INDArray none = Nd4j.exec(buildOp(variant, NmsReference.matrix(data, data[0].length, type.dataType),
                NmsReference.vector(allNan, type.dataType), 6, 0.5, -1.0, ArgForm.SCALAR_ARGS))[0];
        assertSelection(new int[0], none, variant + " " + type + ": all-NaN scores select nothing");
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Variant.class)
    void signedZeroScoresTieByIndex(Variant variant) {
        double[][] boxes = separatedBoxes(4);
        double[][] data = variant == Variant.OVERLAPS ? NmsReference.iouMatrix(boxes) : boxes;
        double[] scores = {0.0, -0.0, 0.0, -0.0};
        int[] expected = {0, 1, 2, 3};
        assertArrayEquals(expected, NmsReference.select(variant, data, scores, 4, 0.5, -1.0), "reference sanity");
        INDArray out = Nd4j.exec(buildOp(variant, NmsReference.matrix(data, data[0].length, DataType.FLOAT),
                NmsReference.vector(scores, DataType.FLOAT), 4, 0.5, -1.0, ArgForm.SCALAR_ARGS))[0];
        assertSelection(expected, out, variant + ": -0.0 and 0.0 are equal scores");
    }

    // ---------------------------------------------------------------------------------
    // Box geometry and overlaps orientation
    // ---------------------------------------------------------------------------------

    @ParameterizedTest(name = "{0}")
    @EnumSource(value = Variant.class, names = {"V2", "V3"})
    void swappedCornersAreTheSameBox(Variant variant) {
        double[][] boxes = {{0, 0, 1, 1}, {1, 1, 0, 0}, {1, 0, 0, 1}, {0, 1, 1, 0}, {3, 3, 4, 4}};
        double[] scores = {0.25, 0.75, 0.5, 0.625, 0.125};
        int[] expected = {1, 4};
        assertArrayEquals(expected, NmsReference.select(variant, boxes, scores, 5, 0.5, 0.0), "reference sanity");
        INDArray out = Nd4j.exec(buildOp(variant, NmsReference.matrix(boxes, 4, DataType.FLOAT),
                NmsReference.vector(scores, DataType.FLOAT), 5, 0.5, 0.0, ArgForm.SCALAR_ARGS))[0];
        assertSelection(expected, out, variant + ": boxes with swapped corners are identical");
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(value = Variant.class, names = {"V2", "V3"})
    void zeroAreaBoxesNeverOverlap(Variant variant) {
        double[][] boxes = {{0, 0, 0, 1}, {0, 0, 0, 1}, {2, 2, 3, 2}, {0, 0, 1, 1}, {0, 0, 1, 1}};
        double[] scores = {0.75, 0.625, 0.5, 0.375, 0.25};
        int[] expected = {0, 1, 2, 3};
        assertArrayEquals(expected, NmsReference.select(variant, boxes, scores, 5, 0.25, 0.0), "reference sanity");
        INDArray out = Nd4j.exec(buildOp(variant, NmsReference.matrix(boxes, 4, DataType.FLOAT),
                NmsReference.vector(scores, DataType.FLOAT), 5, 0.25, 0.0, ArgForm.SCALAR_ARGS))[0];
        assertSelection(expected, out, variant + ": a zero-area box has IoU 0 with every box");
    }

    @Test
    void overlapsReadsCandidateRowAgainstSelectedColumn() {
        // overlaps[1][0] = 0.875 suppresses candidate 1 against selected 0;
        // overlaps[0][1] = 0.125 must not be consulted.
        double[][] overlaps = {{1.0, 0.125}, {0.875, 1.0}};
        double[] scores = {0.75, 0.5};
        assertArrayEquals(new int[]{0}, NmsReference.select(Variant.OVERLAPS, overlaps, scores, 2, 0.5, 0.0));
        INDArray out = Nd4j.exec(buildOp(Variant.OVERLAPS, NmsReference.matrix(overlaps, 2, DataType.FLOAT),
                NmsReference.vector(scores, DataType.FLOAT), 2, 0.5, 0.0, ArgForm.SCALAR_ARGS))[0];
        assertSelection(new int[]{0}, out, "overlaps[candidate][selected] decides suppression");

        double[][] transposed = {{1.0, 0.875}, {0.125, 1.0}};
        INDArray kept = Nd4j.exec(buildOp(Variant.OVERLAPS, NmsReference.matrix(transposed, 2, DataType.FLOAT),
                NmsReference.vector(scores, DataType.FLOAT), 2, 0.5, 0.0, ArgForm.SCALAR_ARGS))[0];
        assertSelection(new int[]{0, 1}, kept, "the transposed entry must not suppress");
    }

    @Test
    void overlapsHonoursThresholdTensors() {
        double[][] overlaps = {{1.0, 0.375, 0.625}, {0.375, 1.0, 0.25}, {0.625, 0.25, 1.0}};
        double[] scores = {0.75, 0.5, 0.25};
        for (double iouThreshold : new double[]{0.3, 0.5, 0.7}) {
            for (double scoreThreshold : new double[]{0.0, 0.3, 0.6}) {
                int[] expected = NmsReference.select(Variant.OVERLAPS, overlaps, scores, 3, iouThreshold, scoreThreshold);
                for (ArgForm form : ArgForm.values()) {
                    INDArray out = Nd4j.exec(buildOp(Variant.OVERLAPS, NmsReference.matrix(overlaps, 3, DataType.FLOAT),
                            NmsReference.vector(scores, DataType.FLOAT), 3, iouThreshold, scoreThreshold, form))[0];
                    assertSelection(expected, out, "overlaps " + form + " iou=" + iouThreshold
                            + " score=" + scoreThreshold + ": threshold tensors must be read");
                }
            }
        }
    }

    /** The overlaps form fed the IoU matrix of a box case selects what v3 selects from the boxes. */
    @ParameterizedTest(name = "{0}")
    @EnumSource(FloatType.class)
    void overlapsOfIouMatrixEqualsV3(FloatType type) {
        for (int seed = 0; seed < 5; seed++) {
            Random rng = new Random(900L + seed);
            int n = 50;
            double iouThreshold = 0.5;
            double[][] boxes = NmsReference.randomBoxes(rng, n, 6, iouThreshold, type.iouMargin);
            double[] scores = NmsReference.distinctScores(rng, n, 128);
            INDArray scoreArr = NmsReference.vector(scores, type.dataType);
            INDArray v3 = Nd4j.exec(buildOp(Variant.V3, NmsReference.matrix(boxes, 4, type.dataType), scoreArr,
                    n, iouThreshold, 0.1, ArgForm.SCALAR_ARGS))[0];
            INDArray overlaps = Nd4j.exec(buildOp(Variant.OVERLAPS,
                    NmsReference.matrix(NmsReference.iouMatrix(boxes), n, type.dataType), scoreArr,
                    n, iouThreshold, 0.1, ArgForm.SCALAR_ARGS))[0];
            int[] expected = NmsReference.select(Variant.V3, boxes, scores, n, iouThreshold, 0.1);
            assertSelection(expected, v3, type + " seed=" + seed + ": v3");
            assertSelection(expected, overlaps, type + " seed=" + seed + ": overlaps of the IoU matrix");
        }
    }

    // ---------------------------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------------------------

    private static void checkAgainstReference(Variant variant, DataType dtype, ArgForm form, double[][] data,
                                              double[] scores, int maxOut, double iouThreshold,
                                              double scoreThreshold, String label) {
        int[] expected = NmsReference.select(variant, data, scores, maxOut, iouThreshold, scoreThreshold);
        int cols = data.length == 0 ? (variant == Variant.OVERLAPS ? 0 : 4) : data[0].length;
        DynamicCustomOp op = buildOp(variant, NmsReference.matrix(data, cols, dtype),
                NmsReference.vector(scores, dtype), maxOut, iouThreshold, scoreThreshold, form);
        INDArray out = Nd4j.exec(op)[0];
        assertSelection(expected, out, label);
    }

    static DynamicCustomOp buildOp(Variant variant, INDArray data, INDArray scores, int maxOut,
                                   double iouThreshold, double scoreThreshold, ArgForm form) {
        DynamicCustomOp op = variant.newOp();
        switch (form) {
            case SCALAR_ARGS:
                op.addInputArgument(data, scores);
                op.addIArgument(maxOut);
                op.addTArgument(iouThreshold, scoreThreshold);
                break;
            case TENSORS_INT32:
                op.addInputArgument(data, scores, Nd4j.scalar(DataType.INT, maxOut),
                        Nd4j.scalar(DataType.FLOAT, (float) iouThreshold),
                        Nd4j.scalar(DataType.FLOAT, (float) scoreThreshold));
                break;
            default:
                op.addInputArgument(data, scores, Nd4j.scalar(DataType.LONG, maxOut),
                        Nd4j.scalar(DataType.DOUBLE, iouThreshold),
                        Nd4j.scalar(DataType.DOUBLE, scoreThreshold));
                break;
        }
        return op;
    }

    private static double[][] separatedBoxes(int n) {
        return NmsReference.separatedBoxes(n);
    }

    private static void assertSelection(int[] expected, INDArray out, String label) {
        NmsReference.assertSelection(expected, out, label);
    }

    private static int pickMaxOut(Random rng, int n) {
        switch (rng.nextInt(4)) {
            case 0:
                return n;
            case 1:
                return n + 1 + rng.nextInt(5);
            case 2:
                return 1 + rng.nextInt(n);
            default:
                return Math.max(1, n / 3);
        }
    }
}
