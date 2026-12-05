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
package org.eclipse.deeplearning4j.nd4j.linalg.convolution;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

/**
 * upsampling2d_bp / upsampling3d_bp over every (gradO, gradI) dtype pair the op admits (DECLARE_TYPES: ANY in,
 * ALL_FLOATS out), in both layouts: gradI[b, s..., c] is the sum of gradO's factor window over it, folded in native's
 * EXACT_DOUBLE_OR_FLOAT32 accumulator in native's window order and rounded once to gradI's type. Native once read and
 * wrote both in one type (CPU gradO's, CUDA gradI's), so a mixed or integer pair was written or read in the wrong type.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class UpsamplingBpTypeParityTest {

    static Stream<Arguments> cases() {
        DataType[][] pairs = {
                {DataType.FLOAT, DataType.FLOAT},
                {DataType.HALF, DataType.HALF},
                {DataType.DOUBLE, DataType.DOUBLE},
                {DataType.FLOAT, DataType.DOUBLE},
                {DataType.DOUBLE, DataType.FLOAT},
                {DataType.HALF, DataType.FLOAT},
                {DataType.BFLOAT16, DataType.DOUBLE},
                {DataType.INT, DataType.FLOAT}};
        List<Arguments> cases = new ArrayList<>();
        for (int spatial : new int[]{2, 3}) {
            for (boolean channelsFirst : new boolean[]{false, true}) {
                for (DataType[] pair : pairs) {
                    cases.add(Arguments.of(spatial, channelsFirst, pair[0], pair[1]));
                }
            }
        }
        return cases.stream();
    }

    /** Unequal factors per axis, so a swapped axis cannot pass. */
    private static long[] factors(int spatial) {
        return spatial == 2 ? new long[]{2, 3} : new long[]{2, 3, 2};
    }

    private static long[] inputSpatial(int spatial) {
        return spatial == 2 ? new long[]{3, 2} : new long[]{2, 3, 2};
    }

    private static long[] layoutShape(long batch, long channels, long[] spatialExtents, boolean channelsFirst) {
        long[] shape = new long[spatialExtents.length + 2];
        shape[0] = batch;
        int first = channelsFirst ? 2 : 1;
        shape[channelsFirst ? 1 : spatialExtents.length + 1] = channels;
        System.arraycopy(spatialExtents, 0, shape, first, spatialExtents.length);
        return shape;
    }

    private static double tolerance(DataType type, double expected) {
        double magnitude = Math.abs(expected);
        switch (type) {
            case DOUBLE:
                return 4 * Math.ulp(magnitude);
            case FLOAT:
                return 0.5 * Math.ulp((float) magnitude);
            case HALF:
                return magnitude * Math.pow(2, -11);
            case BFLOAT16:
                return magnitude * Math.pow(2, -8);
            default:
                return 0.0;
        }
    }

    private static final long BATCH = 2;
    private static final long CHANNELS = 2;

    private static long[] inputShapeOf(int spatial, boolean channelsFirst) {
        return layoutShape(BATCH, CHANNELS, inputSpatial(spatial), channelsFirst);
    }

    private static long[] gradOShapeOf(int spatial, boolean channelsFirst) {
        long[] in = inputSpatial(spatial);
        long[] f = factors(spatial);
        long[] out = new long[spatial];
        for (int k = 0; k < spatial; k++) {
            out[k] = in[k] * f[k];
        }
        return layoutShape(BATCH, CHANNELS, out, channelsFirst);
    }

    /**
     * EXACT_DOUBLE_OR_FLOAT32 over gradO and gradI (kernelspec/AccumulatorPolicyTypes.h, ExactDoubleOrFloat32AccT), the
     * accumulator every upsampling bp helper folds the window in: DOUBLE when either storage is DOUBLE or a 32/64-bit
     * integer (FLOAT32 cannot hold those), FLOAT32 for every other pair. A FLOAT32 pair is never promoted to DOUBLE.
     */
    private static boolean accumulatesInDouble(DataType... types) {
        for (DataType type : types) {
            if (type == DataType.DOUBLE || (type.isIntType() && type.width() >= 4)) {
                return true;
            }
        }
        return false;
    }

    private static long windowSize(int spatial) {
        long size = 1;
        for (long fk : factors(spatial)) {
            size *= fk;
        }
        return size;
    }

    @ParameterizedTest(name = "{0}d_channelsFirst={1}_{2}_into_{3}")
    @MethodSource("cases")
    void gradIIsTheWindowSum(int spatial, boolean channelsFirst, DataType gradOType, DataType gradIType) {
        Nd4j.getRandom().setSeed(11);
        INDArray gradOValues = Nd4j.rand(DataType.DOUBLE, gradOShapeOf(spatial, channelsFirst)).muli(16).subi(8);
        if (!gradOType.isFPType()) {
            gradOValues = Transforms.round(gradOValues);
        }
        INDArray gradO = gradOValues.castTo(gradOType);
        assertGradIIsTheWindowSum(spatial, channelsFirst, gradO, gradIType);
    }

    static Stream<Arguments> integerCases() {
        long pastFloat = (1L << 24) + 1;
        long pastInt32 = (1L << 40) + 1;
        Object[][] rows = {
                {DataType.INT, DataType.FLOAT, pastFloat},
                {DataType.INT, DataType.DOUBLE, pastFloat},
                {DataType.LONG, DataType.FLOAT, pastFloat},
                {DataType.LONG, DataType.DOUBLE, pastInt32}};
        List<Arguments> cases = new ArrayList<>();
        for (int spatial : new int[]{2, 3}) {
            for (boolean channelsFirst : new boolean[]{false, true}) {
                for (Object[] row : rows) {
                    cases.add(Arguments.of(spatial, channelsFirst, row[0], row[1], row[2]));
                }
            }
        }
        return cases.stream();
    }

    /**
     * The accumulator: a 32/64-bit integer gradO folds in DOUBLE (EXACT_DOUBLE_OR_FLOAT32), which holds it exactly. Every
     * gradO element is {@code value}, which FLOAT32 cannot hold (2^24 + 1, 2^40 + 1): FLOAT32 rounds each to value - 1 and
     * sums those exactly, so a FLOAT32 accumulator gives window * (value - 1) where DOUBLE gives window * value. The
     * test first proves the two expectations differ in gradI's type, so the case witnesses the choice, then compares
     * native with the DOUBLE one.
     */
    @ParameterizedTest(name = "{0}d_channelsFirst={1}_{2}_into_{3}_value={4}")
    @MethodSource("integerCases")
    void integerGradOFoldsExactly(int spatial, boolean channelsFirst, DataType gradOType, DataType gradIType,
                                  long value) {
        long window = windowSize(spatial);
        double exactSum = 0;
        float float32Sum = 0f;
        for (long w = 0; w < window; w++) {
            exactSum += (double) value;
            float32Sum += (float) value;
        }
        double exactExpected = Nd4j.scalar(exactSum).castTo(gradIType).getDouble(0);
        double float32Expected = Nd4j.scalar((double) float32Sum).castTo(gradIType).getDouble(0);
        String context = spatial + "d channelsFirst=" + channelsFirst + " " + gradOType + " into " + gradIType
                + " value=" + value;
        assertNotEquals(exactExpected, float32Expected,
                context + ": the case must separate a DOUBLE accumulator from a FLOAT32 one");
        assertEquals(exactSum, (double) window * value, 0.0, context + ": the double window sum is exact");

        INDArray gradO = Nd4j.zeros(gradOType, gradOShapeOf(spatial, channelsFirst)).assign(value);
        assertEquals(value, gradO.getLong(0), context + ": gradO holds the value exactly");
        assertGradIIsTheWindowSum(spatial, channelsFirst, gradO, gradIType);
    }

    /**
     * Runs the op on {@code gradO} into a gradI of {@code gradIType} and checks every gradI element against gradO's
     * factor-window sum of gradO's stored values, folded like native: in the pair's accumulator
     * ({@link #accumulatesInDouble}), over the window row-major (the last spatial axis fastest, the helpers' loop nest),
     * and rounded once to gradI's type.
     */
    private static void assertGradIIsTheWindowSum(int spatial, boolean channelsFirst, INDArray gradO,
                                                  DataType gradIType) {
        DataType gradOType = gradO.dataType();
        long[] f = factors(spatial);
        long[] inputShape = inputShapeOf(spatial, channelsFirst);
        INDArray input = Nd4j.zeros(gradIType, inputShape);
        INDArray gradI = Nd4j.zeros(gradIType, inputShape);

        DynamicCustomOp op = DynamicCustomOp.builder(spatial == 2 ? "upsampling2d_bp" : "upsampling3d_bp")
                .addInputs(input, gradO)
                .addOutputs(gradI)
                .addIntegerArguments(channelsFirst ? 1 : 0)
                .build();
        Nd4j.exec(op);

        String context = spatial + "d channelsFirst=" + channelsFirst + " " + gradOType + " into " + gradIType;
        assertEquals(gradIType, gradI.dataType(), context + ": gradI's type");
        boolean doubleAccumulator = accumulatesInDouble(gradOType, gradIType);
        int first = channelsFirst ? 2 : 1;
        int channelAxis = channelsFirst ? 1 : spatial + 1;
        long[] zCoord = new long[spatial + 2];
        long[] xCoord = new long[spatial + 2];
        long length = gradI.length();
        for (long linear = 0; linear < length; linear++) {
            long rest = linear;
            for (int axis = spatial + 1; axis >= 0; axis--) {
                zCoord[axis] = rest % inputShape[axis];
                rest /= inputShape[axis];
            }
            long windowSize = windowSize(spatial);
            double doubleSum = 0;
            float float32Sum = 0f;
            for (long w = 0; w < windowSize; w++) {
                long r = w;
                xCoord[0] = zCoord[0];
                xCoord[channelAxis] = zCoord[channelAxis];
                for (int k = spatial - 1; k >= 0; k--) {
                    xCoord[first + k] = zCoord[first + k] * f[k] + r % f[k];
                    r /= f[k];
                }
                double value = gradO.getDouble(xCoord);
                doubleSum += value;
                // exact: a FLOAT32 accumulator only ever reads storages FLOAT32 holds exactly
                float32Sum += (float) value;
            }
            double accumulated = doubleAccumulator ? doubleSum : (double) float32Sum;
            double expected = Nd4j.scalar(accumulated).castTo(gradIType).getDouble(0);
            double actual = gradI.getDouble(zCoord);
            assertEquals(expected, actual, tolerance(gradIType, expected),
                    context + ": gradI at linear index " + linear);
        }
    }
}
