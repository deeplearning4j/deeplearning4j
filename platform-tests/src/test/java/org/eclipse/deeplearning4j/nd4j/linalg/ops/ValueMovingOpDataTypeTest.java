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
import org.nd4j.linalg.api.ops.custom.RandomCrop;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Ops that move input values to the output without computing on them (parallel_stack, upsampling2d, upsampling3d,
 * random_crop).
 * The output has the input's type, whatever that type is, both when native allocates the output and when the caller
 * supplies it.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class ValueMovingOpDataTypeTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.BOOL, DataType.INT8, DataType.UINT8, DataType.INT16,
            DataType.UINT16, DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64, DataType.HALF,
            DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};

    private static double[] held(INDArray array) {
        return array.castTo(DataType.DOUBLE).ravel().toDoubleVector();
    }

    /**
     * Runs the op with a native-allocated output and with a caller-supplied output of the input type; both must have
     * {@code type}, {@code shape} and {@code expected} values (C order).
     */
    private static void check(List<String> failures, String what, Supplier<DynamicCustomOp.DynamicCustomOpsBuilder> op,
                              DataType type, long[] shape, double[] expected) {
        for (boolean supplied : new boolean[]{false, true}) {
            String label = what + " " + type + (supplied ? " (output supplied)" : " (output allocated)");
            try {
                DynamicCustomOp.DynamicCustomOpsBuilder builder = op.get();
                if (supplied)
                    builder.addOutputs(Nd4j.create(type, shape));
                INDArray out = Nd4j.exec(builder.build())[0];
                Nd4j.getExecutioner().commit();
                if (out.dataType() != type)
                    failures.add(label + ": output type " + out.dataType());
                if (!Arrays.equals(shape, out.shape()))
                    failures.add(label + ": output shape " + Arrays.toString(out.shape()));
                if (!Arrays.equals(expected, held(out)))
                    failures.add(label + ": " + Arrays.toString(held(out)) + " vs " + Arrays.toString(expected));
            } catch (RuntimeException e) {
                failures.add(label + ": " + e);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void parallelStackKeepsTheInputType(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : TYPES) {
            INDArray first = Nd4j.createFromArray(new double[]{1, 0, 3}).castTo(type);
            INDArray second = Nd4j.createFromArray(new double[]{0, 5, 6}).castTo(type);
            double[] expected = new double[6];
            System.arraycopy(held(first), 0, expected, 0, 3);
            System.arraycopy(held(second), 0, expected, 3, 3);
            check(failures, "parallel_stack", () -> DynamicCustomOp.builder("parallel_stack").addInputs(first, second),
                    type, new long[]{2, 3}, expected);
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void upsamplingKeepsTheInputType(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : TYPES) {
            // one batch, one channel, 2x2 (NCHW); each value repeated over a 2x3 block
            INDArray image = Nd4j.createFromArray(new double[]{1, 0, 3, 4}).reshape(1, 1, 2, 2).castTo(type);
            double[] pixels = held(image);
            double[] expected2d = new double[4 * 6];
            for (int h = 0; h < 4; h++)
                for (int w = 0; w < 6; w++)
                    expected2d[h * 6 + w] = pixels[(h / 2) * 2 + w / 3];
            check(failures, "upsampling2d", () -> DynamicCustomOp.builder("upsampling2d").addInputs(image)
                    .addIntegerArguments(2, 3, 1), type, new long[]{1, 1, 4, 6}, expected2d);

            // one batch, one channel, 1x2x2 (NCDHW); each value repeated over a 2x2x3 block
            INDArray volume = image.reshape(1, 1, 1, 2, 2);
            double[] expected3d = new double[2 * 4 * 6];
            for (int d = 0; d < 2; d++)
                for (int h = 0; h < 4; h++)
                    for (int w = 0; w < 6; w++)
                        expected3d[(d * 4 + h) * 6 + w] = pixels[(h / 2) * 2 + w / 3];
            check(failures, "upsampling3d", () -> DynamicCustomOp.builder("upsampling3d").addInputs(volume)
                    .addIntegerArguments(2, 2, 3, 1), type, new long[]{1, 1, 2, 4, 6}, expected3d);
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void randomCropKeepsTheInputType(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        INDArray full = Nd4j.createFromArray(new int[]{2, 3});
        for (DataType type : TYPES) {
            // a crop of the input's own size has one window: the input
            INDArray grid = Nd4j.createFromArray(new double[][]{{1, 0, 3}, {4, 5, 0}}).castTo(type);
            check(failures, "random_crop", () -> DynamicCustomOp.builder("random_crop").addInputs(grid, full)
                    .addIntegerArguments(7), type, new long[]{2, 3}, held(grid));
            // a one-column crop is one of the three columns
            INDArray column = Nd4j.exec(DynamicCustomOp.builder("random_crop")
                    .addInputs(grid, Nd4j.createFromArray(new int[]{2, 1})).addIntegerArguments(7).build())[0];
            double[] values = held(column);
            double[] cells = held(grid);
            boolean isAColumn = false;
            for (int c = 0; c < 3; c++)
                isAColumn |= values.length == 2 && values[0] == cells[c] && values[1] == cells[3 + c];
            if (column.dataType() != type || !isAColumn)
                failures.add("random_crop column " + type + ": " + column.dataType() + Arrays.toString(values));

            // the output type Java computes for a graph
            SameDiff sd = SameDiff.create();
            SDVariable crop = new RandomCrop(sd, sd.constant("grid", grid), sd.constant("shape", full)).outputVariable();
            if (crop.dataType() != type || !Arrays.equals(held(grid), held(crop.eval())))
                failures.add("random_crop in a graph " + type + ": " + crop.dataType());
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }
}
