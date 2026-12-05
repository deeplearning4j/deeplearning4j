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
import org.junit.jupiter.params.provider.Arguments;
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
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The recurrent ops admit any input type and return floating outputs. Their data input, state, weights and biases are
 * value inputs: each is converted to the output type, which is the join of the floating types among them (the default
 * floating type when none is floating), so an integer input is never rejected and no floating input is narrowed. A
 * sequence-length input is an index: it keeps its integer type. Every op leaves its inputs as they were.
 * One case per op, so that each runs on its own.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class RecurrentValueInputDataTypeTest extends BaseNd4jTestWithBackends {

    private static final int BATCH = 2, FEATURES = 3, UNITS = 2, TIME = 2;

    private static final DataType[] X_TYPES = {DataType.BOOL, DataType.INT8, DataType.UINT8, DataType.INT16,
            DataType.UINT16, DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64, DataType.HALF,
            DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};

    private static final DataType[] OTHER_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.INT32};

    /** One op call: the input shapes, which input is the data input and which (if any) the sequence lengths. */
    private static final class RecurrentCase {
        final String name;
        final String op;
        final long[][] shapes;
        final int dataIndex;
        final int lengthIndex;
        final long[] integerArguments;
        final double[] floatingPointArguments;

        RecurrentCase(String name, String op, long[][] shapes, int dataIndex, int lengthIndex,
                      long[] integerArguments, double[] floatingPointArguments) {
            this.name = name;
            this.op = op;
            this.shapes = shapes;
            this.dataIndex = dataIndex;
            this.lengthIndex = lengthIndex;
            this.integerArguments = integerArguments;
            this.floatingPointArguments = floatingPointArguments;
        }
    }

    private static List<RecurrentCase> recurrentCases() {
        long u = UNITS;
        long[] none = {};
        double[] noFloating = {};
        long[][] rnn = {{TIME, BATCH, FEATURES}, {FEATURES, u}, {u, u}, {2 * u}};
        long[][] bidirectional = {{TIME, BATCH, FEATURES}, {FEATURES, u}, {u, u}, {2 * u}, {FEATURES, u}, {u, u},
                {2 * u}};
        long[][] lstm = {{TIME, BATCH, FEATURES}, {BATCH, u}, {BATCH, u}, {FEATURES, 4 * u}, {u, 4 * u}, {3 * u},
                {u, u}, {4 * u}};
        long[][] lstmCell = {{BATCH, FEATURES}, {BATCH, u}, {BATCH, u}, {FEATURES, 4 * u}, {u, 4 * u}, {3 * u},
                {u, u}, {4 * u}};
        return Arrays.asList(
                new RecurrentCase("gruCell", "gruCell", new long[][]{{BATCH, FEATURES}, {BATCH, u},
                        {FEATURES + u, 2 * u}, {FEATURES + u, u}, {2 * u}, {u}}, 0, -1, none, noFloating),
                // activations sigmoid (2) and tanh (0); no clipping
                new RecurrentCase("gru", "gru", new long[][]{{TIME, BATCH, FEATURES}, {BATCH, u}, {FEATURES, 3 * u},
                        {u, 3 * u}, {3 * u}}, 0, -1, new long[]{2, 0}, new double[]{0, 0, 0, 0, 0}),
                // no peephole, no projection; no clipping, forget bias 1
                new RecurrentCase("lstmCell", "lstmCell", lstmCell, 0, -1, new long[]{0, 0}, new double[]{0, 0, 1}),
                new RecurrentCase("lstm", "lstm", lstm, 0, -1, new long[]{0, 0}, new double[]{0, 0, 1}),
                new RecurrentCase("lstmBlockCell", "lstmBlockCell", new long[][]{{BATCH, FEATURES}, {BATCH, u},
                        {BATCH, u}, {FEATURES + u, 4 * u}, {u}, {u}, {u}, {4 * u}}, 0, -1, new long[]{0},
                        new double[]{1, 0}),
                // input 0 is the scalar maximum sequence length, input 1 the data
                new RecurrentCase("lstmBlock", "lstmBlock", new long[][]{{}, {TIME, BATCH, FEATURES}, {BATCH, u},
                        {BATCH, u}, {FEATURES + u, 4 * u}, {u}, {u}, {u}, {4 * u}}, 1, 0, new long[]{0, 0},
                        new double[]{1, 0}),
                new RecurrentCase("static_rnn", "static_rnn", rnn, 0, -1, none, noFloating),
                new RecurrentCase("static_rnn with an initial state", "static_rnn", new long[][]{rnn[0], rnn[1],
                        rnn[2], rnn[3], {BATCH, u}}, 0, -1, none, noFloating),
                new RecurrentCase("static_rnn with sequence lengths", "static_rnn", new long[][]{rnn[0], rnn[1],
                        rnn[2], rnn[3], {BATCH}}, 0, 4, none, noFloating),
                new RecurrentCase("dynamic_rnn", "dynamic_rnn", rnn, 0, -1, new long[]{1}, noFloating),
                new RecurrentCase("dynamic_rnn with sequence lengths", "dynamic_rnn", new long[][]{rnn[0], rnn[1],
                        rnn[2], rnn[3], {BATCH}}, 0, 4, new long[]{1}, noFloating),
                new RecurrentCase("static_bidirectional_rnn", "static_bidirectional_rnn", bidirectional, 0, -1, none,
                        noFloating),
                new RecurrentCase("dynamic_bidirectional_rnn", "dynamic_bidirectional_rnn", bidirectional, 0, -1,
                        new long[]{1}, noFloating),
                new RecurrentCase("sruCell", "sruCell", new long[][]{{BATCH, FEATURES}, {BATCH, FEATURES},
                        {FEATURES, 3 * FEATURES}, {2 * FEATURES}}, 0, -1, none, noFloating),
                new RecurrentCase("sru", "sru", new long[][]{{BATCH, FEATURES, TIME}, {3 * FEATURES, FEATURES},
                        {2 * FEATURES}, {BATCH, FEATURES}}, 0, -1, none, noFloating));
    }

    private static Stream<Arguments> cases() {
        List<RecurrentCase> cases = recurrentCases();
        return BACKENDS.stream().flatMap(backend -> cases.stream().map(c -> Arguments.of(backend, c.name, c)));
    }

    /**
     * Whole values for the data input, which every type holds exactly (non-negative when {@code signed} is false);
     * multiples of 1/8 for the state, weights and biases.
     */
    private static INDArray filled(long[] shape, boolean whole, boolean signed, int seed) {
        long length = 1;
        for (long size : shape)
            length *= size;
        double[] data = new double[(int) length];
        for (int i = 0; i < length; i++)
            data[i] = whole ? ((i + seed) % 5) - (signed ? 2 : 0) : 0.125 * (((i * 3 + seed) % 7) - 3);
        INDArray array = Nd4j.createFromArray(data);
        return shape.length == 1 ? array : array.reshape(shape);
    }

    private static INDArray[] inputs(RecurrentCase c, DataType dataType, DataType otherType) {
        INDArray[] in = new INDArray[c.shapes.length];
        for (int i = 0; i < in.length; i++) {
            if (i == c.lengthIndex) {
                // every sequence runs for the full time, so that the lengths do not change the values
                in[i] = c.shapes[i].length == 0 ? Nd4j.scalar((long) TIME)
                        : Nd4j.createFromArray(new long[]{TIME, TIME});
            } else if (i == c.dataIndex) {
                in[i] = filled(c.shapes[i], true, dataType.isFPType() || dataType.isSigned(), i).castTo(dataType);
            } else {
                in[i] = filled(c.shapes[i], false, true, i).castTo(otherType);
            }
        }
        return in;
    }

    private static INDArray[] exec(RecurrentCase c, INDArray[] in) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(c.op).addInputs(in);
        if (c.integerArguments.length > 0)
            builder.addIntegerArguments(c.integerArguments);
        if (c.floatingPointArguments.length > 0)
            builder.addFloatingPointArguments(Arrays.stream(c.floatingPointArguments).boxed().toArray(Double[]::new));
        INDArray[] out = Nd4j.exec(builder.build());
        Nd4j.getExecutioner().commit();
        return out;
    }

    private static double[] held(INDArray array) {
        return array.castTo(DataType.DOUBLE).ravel().toDoubleVector();
    }

    /** The type-promotion join of the floating types among {@code types}; the default floating type when none is. */
    private static DataType joinOfFloating(DataType... types) {
        DataType joined = null;
        for (DataType type : types) {
            if (type.isFPType())
                joined = joined == null ? type : joined.resultType(type);
        }
        return joined == null ? Nd4j.defaultFloatingPointType() : joined;
    }

    /** Relative error a computation carried out in {@code type} may differ from the same one in DOUBLE by. */
    private static double tolerance(DataType type) {
        switch (type) {
            case BFLOAT16:
                return 5e-2;
            case HALF:
                return 5e-3;
            case FLOAT:
                return 1e-5;
            default:
                return 1e-9;
        }
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("cases")
    public void outputHasTheJoinOfTheFloatingValueInputTypes(Nd4jBackend backend, String name, RecurrentCase c) {
        List<String> failures = new ArrayList<>();

        // the op computes something: its all-DOUBLE outputs are finite and not all zero
        INDArray[] inDouble = exec(c, inputs(c, DataType.DOUBLE, DataType.DOUBLE));
        for (int k = 0; k < inDouble.length; k++) {
            double largest = 0;
            for (double value : held(inDouble[k])) {
                assertTrue(Double.isFinite(value), name + ": output " + k + " is not finite");
                largest = Math.max(largest, Math.abs(value));
            }
            assertTrue(largest > 1e-3, name + ": output " + k + " is all zero");
        }

        for (DataType dataType : X_TYPES) {
            for (DataType otherType : OTHER_TYPES) {
                String what = name + " of " + dataType + " data beside " + otherType + " state and weights";
                INDArray[] typed = inputs(c, dataType, otherType);
                INDArray[] before = new INDArray[typed.length];
                INDArray[] reference = new INDArray[typed.length];
                for (int i = 0; i < typed.length; i++) {
                    before[i] = typed[i].dup();
                    reference[i] = i == c.lengthIndex ? typed[i].dup() : typed[i].castTo(DataType.DOUBLE);
                }
                DataType expectedType = joinOfFloating(dataType, otherType);
                try {
                    INDArray[] expected = exec(c, reference);
                    INDArray[] out = exec(c, typed);
                    for (int i = 0; i < typed.length; i++) {
                        if (before[i].dataType() != typed[i].dataType() || !before[i].equals(typed[i]))
                            failures.add(what + ": input " + i + " changed");
                    }
                    if (out.length != expected.length) {
                        failures.add(what + ": " + out.length + " outputs vs " + expected.length);
                        continue;
                    }
                    for (int k = 0; k < out.length; k++) {
                        if (out[k].dataType() != expectedType)
                            failures.add(what + ": output " + k + " type " + out[k].dataType() + " vs "
                                    + expectedType);
                        double[] values = held(out[k]);
                        double[] wanted = held(expected[k]);
                        double tolerance = tolerance(out[k].dataType());
                        boolean same = values.length == wanted.length;
                        for (int i = 0; same && i < wanted.length; i++)
                            same = Math.abs(values[i] - wanted[i]) <= tolerance * Math.max(1, Math.abs(wanted[i]));
                        if (!same)
                            failures.add(what + ": output " + k + " " + Arrays.toString(values) + " vs "
                                    + Arrays.toString(wanted));
                    }
                } catch (RuntimeException e) {
                    String message = String.valueOf(e.getMessage()).replace('\n', ' ');
                    failures.add(what + ": " + e.getClass().getSimpleName() + " "
                            + message.substring(0, Math.min(200, message.length())));
                }
            }
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sruCellRejectsAnInputThatIsNotRank2(Nd4jBackend backend) {
        // [bS, inSize] is the contract; the body read sizeAt(0) and sizeAt(1) of whatever rank it was given.
        INDArray cellState = Nd4j.rand(DataType.FLOAT, BATCH, FEATURES);
        INDArray weights = Nd4j.rand(DataType.FLOAT, FEATURES, 3 * FEATURES);
        INDArray biases = Nd4j.rand(DataType.FLOAT, 2 * FEATURES);
        INDArray rank3 = Nd4j.rand(DataType.FLOAT, BATCH, FEATURES, 1);
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(DynamicCustomOp.builder("sruCell").addInputs(rank3, cellState, weights, biases).build()));
        INDArray rank1 = Nd4j.rand(DataType.FLOAT, FEATURES);
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(DynamicCustomOp.builder("sruCell").addInputs(rank1, cellState, weights, biases).build()));
        // the well-formed call runs
        INDArray rank2 = Nd4j.rand(DataType.FLOAT, BATCH, FEATURES);
        INDArray[] out = Nd4j.exec(DynamicCustomOp.builder("sruCell").addInputs(rank2, cellState, weights, biases).build());
        assertTrue(out.length == 2 && out[0].rank() == 2 && out[1].rank() == 2);
    }
}
