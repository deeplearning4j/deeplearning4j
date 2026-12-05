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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Collections;
import java.util.Map;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * {@code segment_mean} / {@code unsorted_segment_mean} always output a floating type
 * (DataTypeUtils::pickFloatingType in segment_mean.cpp / unsorted_segment_mean.cpp) and the
 * mean is one division of the finished sum (ADR "0132 - Segment op semantics.md"). The cases
 * below use counts that are powers of two so the true mean is an exact binary fraction
 * (1.25, 2.5, 3.5, 100000.5): any bug that truncates an intermediate to an integer type, or
 * that computes a running average incrementally instead of sum-then-divide-once under finite
 * precision, is caught exactly, with zero tolerance. One id is skipped in both the sorted and
 * unsorted cases so a class with no rows exercises the ADR's "empty segment is 0" rule for
 * {@code MEAN} on integer input. {@link SegmentSemanticsTest} already covers float/double/UINT8
 * input for mean with a tolerance; this class is the integer-input, exact-value complement.
 *
 * <p>{@code unsorted_segment_sqrt_n} is also covered here (there is no sorted
 * {@code segment_sqrt_n} op). Like the mean, it takes integer data, sums it in DOUBLE and writes a
 * floating output (ADR 0132); the formula (sum / sqrt(count)) is checked with counts that are
 * perfect squares (4), keeping the division exact. The SameDiff cases check that the Java ops
 * predict the floating output type the native shape function produces for integer data. That
 * type is the default floating type, so every case runs under both FLOAT and DOUBLE defaults.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class SegmentMeanIntegerExactnessTest extends BaseNd4jTestWithBackends {

    private static INDArray exec(DynamicCustomOp op) {
        return Nd4j.exec(op)[0];
    }

    /**
     * Integer data gives the default floating type, which {@link Nd4j#setDefaultDataTypes} sets for
     * Java and native together; each case runs under FLOAT and DOUBLE defaults.
     */
    private static void forEachDefaultFloatingType(Consumer<DataType> body) {
        DataType defaultType = Nd4j.dataType();
        DataType previous = Nd4j.defaultFloatingPointType();
        try {
            for (DataType floating : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
                Nd4j.setDefaultDataTypes(defaultType, floating);
                assertEquals(floating, Nd4j.getEnvironment().defaultFloatDataType(),
                        "native default floating type follows Nd4j.setDefaultDataTypes");
                body.accept(floating);
            }
        } finally {
            Nd4j.setDefaultDataTypes(defaultType, previous);
        }
    }

    // ------------------------------------------------------------------------------------------------ segment_mean

    /**
     * Sorted ids 0,0,0,0,1,1,3,3: id 2 has no row. Means: 5/4=1.25, 200001/2=100000.5, 0 (empty),
     * 5/2=2.5. 100000 stays exact in a FLOAT accumulator (well under 2^24) and the fractions are
     * exact binary halves/quarters, so the comparison below is exact.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sortedSegmentMeanOfIntegersIsExact(Nd4jBackend backend) {
        long[] ids = {0, 0, 0, 0, 1, 1, 3, 3};
        double[] values = {1, 1, 1, 2, 100000, 100001, 7, -2};
        double[] expected = {1.25, 100000.5, 0.0, 2.5};
        forEachDefaultFloatingType(floating -> {
            for (DataType intType : new DataType[]{DataType.INT32, DataType.INT64}) {
                INDArray data = Nd4j.createFromArray(values).castTo(intType);
                INDArray idx = Nd4j.createFromArray(ids).castTo(DataType.INT32);
                DynamicCustomOp op = DynamicCustomOp.builder("segment_mean").addInputs(data, idx).build();
                INDArray result = exec(op);
                assertEquals(floating, result.dataType(), intType + ": segment_mean output dtype");
                for (int i = 0; i < expected.length; i++)
                    assertEquals(expected[i], result.getDouble(i), intType + " " + floating + ": class " + i);
            }
        });
    }

    /**
     * Same discriminator for the unsorted op: classes visited out of order, numOfClasses given as
     * an IArg, class 2 empty. Means: 10/4=2.5, 7/2=3.5, 0 (empty), 5/2=2.5.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void unsortedSegmentMeanOfIntegersIsExact(Nd4jBackend backend) {
        long[] ids = {3, 0, 1, 0, 3, 0, 1, 0};
        double[] values = {9, 1, 5, 3, -4, 2, 2, 4};
        double[] expected = {2.5, 3.5, 0.0, 2.5};
        forEachDefaultFloatingType(floating -> {
            for (DataType intType : new DataType[]{DataType.INT32, DataType.INT64}) {
                INDArray data = Nd4j.createFromArray(values).castTo(intType);
                INDArray idx = Nd4j.createFromArray(ids).castTo(DataType.INT32);
                DynamicCustomOp op = DynamicCustomOp.builder("unsorted_segment_mean").addInputs(data, idx)
                        .addIntegerArguments(expected.length).build();
                INDArray result = exec(op);
                assertEquals(floating, result.dataType(), intType + ": unsorted_segment_mean output dtype");
                for (int i = 0; i < expected.length; i++)
                    assertEquals(expected[i], result.getDouble(i), intType + " " + floating + ": class " + i);
            }
        });
    }

    // ------------------------------------------------------------------------------------------------ sqrt_n

    /**
     * Integer data sums in DOUBLE (AccFloat) and is divided once. Class 0 holds 16777217, 1, 1, 1:
     * the DOUBLE sum 16777220 / sqrt(4) = 8388610 (exact in the FLOAT output), where a FLOAT
     * accumulator would round down 16777217 to 16777216 and absorb every +1, giving 8388608. Class 1 is
     * 3+5+7+9 = 24, / 2 = 12; class 2 is empty (0).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void unsortedSegmentSqrtNOfIntegersSumsInDouble(Nd4jBackend backend) {
        long[] ids = {0, 1, 0, 1, 0, 1, 0, 1};
        long[] values = {16777217, 3, 1, 5, 1, 7, 1, 9};
        double[] expected = {8388610.0, 12.0, 0.0};
        forEachDefaultFloatingType(floating -> {
            for (DataType intType : new DataType[]{DataType.INT32, DataType.INT64}) {
                INDArray data = Nd4j.createFromArray(values).castTo(intType);
                INDArray idx = Nd4j.createFromArray(ids).castTo(DataType.INT32);
                DynamicCustomOp op = DynamicCustomOp.builder("unsorted_segment_sqrt_n").addInputs(data, idx)
                        .addIntegerArguments(expected.length).build();
                INDArray result = exec(op);
                assertEquals(floating, result.dataType(), intType + ": unsorted_segment_sqrt_n output dtype");
                for (int i = 0; i < expected.length; i++)
                    assertEquals(expected[i], result.getDouble(i), intType + " " + floating + ": class " + i);
            }
        });
    }

    /**
     * SameDiff allocates outputs from the Java op's predicted type, so integer data must predict the
     * floating type the native shape function picks; an integer prediction fails the native
     * floating-output check.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sameDiffPredictsFloatingOutputForIntegerMeanAndSqrtN(Nd4jBackend backend) {
        forEachDefaultFloatingType(floating -> {
            INDArray values = Nd4j.createFromArray(new int[]{1, 2, 3, 6});
            INDArray ids = Nd4j.createFromArray(new int[]{0, 0, 1, 1});
            SameDiff sd = SameDiff.create();
            SDVariable data = sd.placeHolder("data", DataType.INT32, 4);
            SDVariable segmentIds = sd.constant("ids", ids);
            SDVariable sortedMean = sd.segmentMean("sortedMean", data, segmentIds);
            SDVariable unsortedMean = sd.unsortedSegmentMean("unsortedMean", data, segmentIds, 2);
            SDVariable sqrtN = sd.unsortedSegmentSqrtN("sqrtN", data, segmentIds, 2);
            assertEquals(floating, sortedMean.dataType(), "segment_mean predicted dtype");
            assertEquals(floating, unsortedMean.dataType(), "unsorted_segment_mean predicted dtype");
            assertEquals(floating, sqrtN.dataType(), "unsorted_segment_sqrt_n predicted dtype");

            Map<String, INDArray> out = sd.output(Collections.singletonMap("data", values),
                    "sortedMean", "unsortedMean", "sqrtN");
            // The arrays SameDiff returns have the predicted type, not the native default of another run.
            assertEquals(floating, out.get("sortedMean").dataType(), "segment_mean output dtype");
            assertEquals(floating, out.get("unsortedMean").dataType(), "unsorted_segment_mean output dtype");
            assertEquals(floating, out.get("sqrtN").dataType(), "unsorted_segment_sqrt_n output dtype");
            assertEquals(Nd4j.createFromArray(1.5, 4.5).castTo(floating), out.get("sortedMean"));
            assertEquals(Nd4j.createFromArray(1.5, 4.5).castTo(floating), out.get("unsortedMean"));
            // 3 / sqrt(2) and 9 / sqrt(2), computed in DOUBLE and rounded once to the output type
            assertEquals(Nd4j.createFromArray(3.0 / Math.sqrt(2.0), 9.0 / Math.sqrt(2.0)).castTo(floating),
                    out.get("sqrtN"));
        });
    }

    /**
     * On floating input, sqrt_n is sum / sqrt(count). Counts of 4 keep
     * sqrt(count) = 2 exact, so 8/2=4.0 and -10/2=-5.0 compare exactly; class 2 is empty (0.0).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void unsortedSegmentSqrtNOfFloatingInputIsExact(Nd4jBackend backend) {
        long[] ids = {0, 1, 0, 0, 0, 1, 1, 1};
        double[] values = {2, -3, 2, 2, 2, -2, -3, -2};
        double[] expected = {4.0, -5.0, 0.0};
        for (DataType floatType : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            INDArray data = Nd4j.createFromArray(values).castTo(floatType);
            INDArray idx = Nd4j.createFromArray(ids).castTo(DataType.INT32);
            DynamicCustomOp op = DynamicCustomOp.builder("unsorted_segment_sqrt_n").addInputs(data, idx)
                    .addIntegerArguments(expected.length).build();
            INDArray result = exec(op);
            assertEquals(floatType, result.dataType(), floatType + ": unsorted_segment_sqrt_n output dtype");
            for (int i = 0; i < expected.length; i++)
                assertEquals(expected[i], result.getDouble(i), floatType + ": class " + i);
        }
    }
}
