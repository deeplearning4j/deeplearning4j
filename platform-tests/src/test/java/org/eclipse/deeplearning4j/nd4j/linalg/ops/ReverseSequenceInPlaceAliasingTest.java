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
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * {@code reverse_sequence}'s CPU helper (helpers/cpu/reverse.cpp, reverseSequence_) special-cases
 * literal aliasing: {@code const bool inPlace = (inBuf == outBuf);} and, when true, only the front
 * half of each sequence drives the swap ({@code seqIdx >= length / 2} is skipped) so every pair is
 * exchanged exactly once instead of racing a plain coordinate-remapped copy against itself. This
 * is a deliberate contract, not an incidental one, so it is worth a dedicated regression: the same
 * literal {@code INDArray} passed as both input and output of {@code reverse_sequence} must give
 * the same result as running the op out of place on a copy of the same data, for both operand
 * orders of (seqDim, batchDim) and for sequence lengths 0 (no-op), 1 (no-op; a single element
 * reversed is itself) and full-length (a complete reversal).
 *
 * {@link ReverseSequenceViewRegressionTest} already covers strided/offset views with distinct
 * input and output operands; this class is the literal-aliasing complement.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class ReverseSequenceInPlaceAliasingTest extends BaseNd4jTestWithBackends {

    private static void reverseSequence(INDArray input, INDArray output, INDArray seqLengths, int seqDim,
                                        int batchDim) {
        Nd4j.exec(DynamicCustomOp.builder("reverse_sequence").addInputs(input, seqLengths).addOutputs(output)
                .addIntegerArguments(seqDim, batchDim).build());
    }

    /** Independent reference: row b, position t < lengths[b] comes from lengths[b]-1-t; else unchanged. */
    private static double[][] reference(double[][] grid, int[] lengths, boolean batchIsRow) {
        int rows = grid.length, cols = grid[0].length;
        double[][] out = new double[rows][cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int batch = batchIsRow ? r : c;
                int seqIdx = batchIsRow ? c : r;
                int length = lengths[batch];
                boolean reversedIdx = seqIdx < length;
                int sourceSeqIdx = reversedIdx ? length - 1 - seqIdx : seqIdx;
                out[r][c] = batchIsRow ? grid[r][sourceSeqIdx] : grid[sourceSeqIdx][c];
            }
        }
        return out;
    }

    /**
     * batch (axis 0, 3 rows) x time (axis 1, 5 columns): seqDim=1, batchDim=0. Lengths 0, 1, 5
     * (= the full time extent) cover the no-op, single-element-no-op and full-reversal cases in
     * one array.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void batchRowsTimeColumnsInPlaceMatchesOutOfPlace(Nd4jBackend backend) {
        int[] lengths = {0, 1, 5};
        double[][] grid = new double[3][5];
        for (int b = 0; b < 3; b++)
            for (int t = 0; t < 5; t++)
                grid[b][t] = 10.0 * b + t;
        double[][] expected = reference(grid, lengths, true);

        INDArray base = Nd4j.create(grid);
        INDArray seqLengths = Nd4j.createFromArray(lengths);

        INDArray outOfPlaceSrc = base.dup();
        INDArray outOfPlaceDst = Nd4j.create(DataType.DOUBLE, 3, 5);
        reverseSequence(outOfPlaceSrc, outOfPlaceDst, seqLengths, 1, 0);

        INDArray inPlace = base.dup();
        reverseSequence(inPlace, inPlace, seqLengths, 1, 0);

        for (int b = 0; b < 3; b++) {
            for (int t = 0; t < 5; t++) {
                assertEquals(expected[b][t], outOfPlaceDst.getDouble(b, t), "out of place (" + b + "," + t + ")");
                assertEquals(expected[b][t], inPlace.getDouble(b, t), "in place (" + b + "," + t + ")");
            }
        }
        assertEquals(outOfPlaceDst, inPlace, "in-place result must equal the out-of-place result");
    }

    /**
     * time (axis 0, 5 rows) x batch (axis 1, 3 columns): seqDim=0, batchDim=1 — the operand order
     * flipped. Same lengths 0, 1, 5.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void timeRowsBatchColumnsInPlaceMatchesOutOfPlace(Nd4jBackend backend) {
        int[] lengths = {0, 1, 5};
        double[][] grid = new double[5][3];
        for (int t = 0; t < 5; t++)
            for (int b = 0; b < 3; b++)
                grid[t][b] = 10.0 * b + t;
        double[][] expected = reference(grid, lengths, false);

        INDArray base = Nd4j.create(grid);
        INDArray seqLengths = Nd4j.createFromArray(lengths);

        INDArray outOfPlaceSrc = base.dup();
        INDArray outOfPlaceDst = Nd4j.create(DataType.DOUBLE, 5, 3);
        reverseSequence(outOfPlaceSrc, outOfPlaceDst, seqLengths, 0, 1);

        INDArray inPlace = base.dup();
        reverseSequence(inPlace, inPlace, seqLengths, 0, 1);

        for (int t = 0; t < 5; t++) {
            for (int b = 0; b < 3; b++) {
                assertEquals(expected[t][b], outOfPlaceDst.getDouble(t, b), "out of place (" + t + "," + b + ")");
                assertEquals(expected[t][b], inPlace.getDouble(t, b), "in place (" + t + "," + b + ")");
            }
        }
        assertEquals(outOfPlaceDst, inPlace, "in-place result must equal the out-of-place result");
    }
}
