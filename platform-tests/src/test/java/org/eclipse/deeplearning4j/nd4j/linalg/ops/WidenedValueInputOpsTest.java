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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Ops whose descriptors were widened on 2026-11-25 so that integer and bool inputs run instead of being refused
 * (ADR-0131 VALUE-input legalization, ADR-0134 nearest-neighbour storage). Each case runs the op on non-floating
 * inputs and on the same values cast to DOUBLE, and checks the output type, the values against that reference, and
 * that no input changed.
 * <ul>
 *   <li>A converted VALUE input computes in the floating output type: digamma, mergeavg(_bp), pnormpool2d(_bp),
 *   prelu(_bp), crop_and_resize boxes and the *_loss_grad ops. pnormpool2d used to compute 1/p in the integer type, so
 *   every output was pow(sum, 0) = 1.</li>
 *   <li>biasadd(_bp) and resize_nearest_neighbor keep integer storage: an integer sum and a nearest copy are exact.</li>
 *   <li>mergeadd and unique take BOOL: mergeadd of BOOL is a logical OR.</li>
 * </ul>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class WidenedValueInputOpsTest extends BaseNd4jTestWithBackends {

    private static final DataType[] INTEGERS = {DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16,
            DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64};

    private static final DataType[] NON_FLOATING = {DataType.BOOL, DataType.INT8, DataType.UINT8, DataType.INT16,
            DataType.UINT16, DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64};

    /** Relative tolerance of a default-floating (FLOAT) result against its DOUBLE reference. */
    private static final double TOLERANCE = 1e-5;

    /** One op invocation: its inputs and arguments. */
    private static final class Call {
        final String op;
        final INDArray[] inputs;
        long[] iArgs = new long[0];
        double[] tArgs = new double[0];

        Call(String op, INDArray... inputs) {
            this.op = op;
            this.inputs = inputs;
        }

        Call iArgs(long... values) {
            iArgs = values;
            return this;
        }

        Call tArgs(double... values) {
            tArgs = values;
            return this;
        }

        /** The same call with every input cast to DOUBLE (the reference). */
        Call asDouble() {
            INDArray[] cast = new INDArray[inputs.length];
            for (int i = 0; i < inputs.length; i++)
                cast[i] = inputs[i].castTo(DataType.DOUBLE);
            return new Call(op, cast).iArgs(iArgs).tArgs(tArgs);
        }

        INDArray[] exec() {
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(inputs);
            if (iArgs.length > 0) builder.addIntegerArguments(iArgs);
            if (tArgs.length > 0) builder.addFloatingPointArguments(Arrays.stream(tArgs).boxed().toArray(Double[]::new));
            INDArray[] out = Nd4j.exec(builder.build());
            Nd4j.getExecutioner().commit();
            return out;
        }

        String describe() {
            StringBuilder sb = new StringBuilder(op).append('(');
            for (int i = 0; i < inputs.length; i++)
                sb.append(i == 0 ? "" : ", ").append(inputs[i].dataType()).append(Arrays.toString(inputs[i].shape()));
            return sb.append(')').toString();
        }
    }

    private static double[] held(INDArray array) {
        return array.castTo(DataType.DOUBLE).ravel().toDoubleVector();
    }

    private static boolean close(double actual, double expected) {
        if (Double.isNaN(expected)) return Double.isNaN(actual);
        if (Double.isInfinite(expected)) return actual == expected;
        return Math.abs(actual - expected) <= TOLERANCE * Math.max(1, Math.abs(expected));
    }

    /**
     * Run {@code call} and its DOUBLE reference; output i must have type {@code expectedTypes[i]} (null: any floating
     * type) and the reference's values.
     */
    private static void check(List<String> failures, Call call, DataType... expectedTypes) {
        String what = call.describe();
        INDArray[] before = new INDArray[call.inputs.length];
        for (int i = 0; i < before.length; i++)
            before[i] = call.inputs[i].dup();
        try {
            INDArray[] reference = call.asDouble().exec();
            INDArray[] out = call.exec();
            for (int i = 0; i < before.length; i++) {
                if (before[i].dataType() != call.inputs[i].dataType() || !before[i].equals(call.inputs[i]))
                    failures.add(what + ": input " + i + " changed");
            }
            if (out.length != reference.length) {
                failures.add(what + ": " + out.length + " outputs vs " + reference.length);
                return;
            }
            for (int o = 0; o < out.length; o++) {
                DataType expected = o < expectedTypes.length ? expectedTypes[o] : null;
                if (expected == null ? !out[o].dataType().isFPType() : out[o].dataType() != expected)
                    failures.add(what + ": output " + o + " type " + out[o].dataType() + " vs "
                            + (expected == null ? "a floating type" : expected));
                double[] actual = held(out[o]);
                double[] wanted = held(reference[o]);
                if (actual.length != wanted.length) {
                    failures.add(what + ": output " + o + " has " + actual.length + " values vs " + wanted.length);
                    continue;
                }
                for (int k = 0; k < wanted.length; k++) {
                    if (!close(actual[k], wanted[k])) {
                        failures.add(what + ": output " + o + " " + Arrays.toString(actual) + " vs "
                                + Arrays.toString(wanted));
                        break;
                    }
                }
            }
        } catch (RuntimeException e) {
            failures.add(what + ": " + e);
        }
    }

    private static void assertNoFailures(List<String> failures) {
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void lossGradientsConvertNonFloatingPredictionsAndLabels(Nd4jBackend backend) {
        DataType floating = Nd4j.defaultFloatingPointType();
        INDArray predictions = Nd4j.createFromArray(new double[][]{{0, 1}, {1, 0}});
        INDArray labels = Nd4j.createFromArray(new double[][]{{1, 1}, {0, 0}});
        INDArray weights = Nd4j.createFromArray(new double[][]{{0.5, 1}, {1, 2}}).castTo(floating);
        List<String> failures = new ArrayList<>();
        for (DataType dtype : NON_FLOATING) {
            INDArray p = predictions.castTo(dtype);
            INDArray l = labels.castTo(dtype);
            for (long reduction : new long[]{0, 1, 2, 3}) {
                check(failures, new Call("absolute_difference_loss_grad", p, weights, l).iArgs(reduction),
                        floating, floating, floating);
                check(failures, new Call("hinge_loss_grad", p, weights, l).iArgs(reduction),
                        floating, floating, floating);
                check(failures, new Call("huber_loss_grad", p, weights, l).iArgs(reduction).tArgs(0.5),
                        floating, floating, floating);
                check(failures, new Call("log_loss_grad", p, weights, l).iArgs(reduction).tArgs(1e-2),
                        floating, floating, floating);
                check(failures, new Call("mean_sqerr_loss_grad", p, weights, l).iArgs(reduction),
                        floating, floating, floating);
            }
        }
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void biasAddKeepsIntegerStorage(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(new double[][]{{1, 2}, {3, 4}});
        INDArray bias = Nd4j.createFromArray(new double[]{10, 20});
        INDArray gradO = Nd4j.createFromArray(new double[][]{{1, 2}, {3, 4}});
        List<String> failures = new ArrayList<>();
        for (DataType dtype : INTEGERS) {
            check(failures, new Call("biasadd", x.castTo(dtype), bias.castTo(dtype)), dtype);
            check(failures, new Call("biasadd_bp", x.castTo(dtype), bias.castTo(dtype), gradO.castTo(dtype)),
                    dtype, dtype);
        }
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void digammaOfNonFloatingInputIsTheRealDigamma(Nd4jBackend backend) {
        DataType floating = Nd4j.defaultFloatingPointType();
        // BOOL holds every entry as 1 (digamma(1) = -gamma); no pole at a non-positive integer is fed
        INDArray x = Nd4j.createFromArray(new double[][]{{1, 2}, {3, 4}});
        List<String> failures = new ArrayList<>();
        for (DataType dtype : NON_FLOATING)
            check(failures, new Call("digamma", x.castTo(dtype)), floating);
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mergeAverageOfNonFloatingInputsIsTheRealMean(Nd4jBackend backend) {
        DataType floating = Nd4j.defaultFloatingPointType();
        INDArray a = Nd4j.createFromArray(new double[]{1, 2, 3, 4});
        INDArray b = Nd4j.createFromArray(new double[]{6, 7, 9, 12});
        INDArray gradient = Nd4j.createFromArray(new double[]{1, 3, 5, 7}).castTo(floating);
        List<String> failures = new ArrayList<>();
        for (DataType dtype : NON_FLOATING) {
            check(failures, new Call("mergeavg", a.castTo(dtype), b.castTo(dtype)), floating);
            check(failures, new Call("mergeavg", a.castTo(dtype), b.castTo(floating)), floating);
            // each gradient takes a floating forward input's type, else the incoming gradient's
            check(failures, new Call("mergeavg_bp", a.castTo(dtype), b.castTo(dtype), gradient), floating, floating);
        }
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mergeAddTakesBoolAndConvertsMixedInputs(Nd4jBackend backend) {
        DataType floating = Nd4j.defaultFloatingPointType();
        List<String> failures = new ArrayList<>();
        // BOOL: a logical OR
        INDArray p = Nd4j.createFromArray(true, false, false, true);
        INDArray q = Nd4j.createFromArray(false, false, true, true);
        try {
            INDArray out = new Call("mergeadd", p, q).exec()[0];
            INDArray expected = Nd4j.createFromArray(true, false, true, true);
            if (out.dataType() != DataType.BOOL || !out.equals(expected))
                failures.add("mergeadd(BOOL, BOOL): " + out + " vs " + expected);
        } catch (RuntimeException e) {
            failures.add("mergeadd(BOOL, BOOL): " + e);
        }
        // a floating first input: every other input converts to its type, never reinterpreted
        INDArray a = Nd4j.createFromArray(new double[]{0.5, 1.5, 2.5, 3.5}).castTo(floating);
        INDArray b = Nd4j.createFromArray(new double[]{1, 2, 3, 4});
        for (DataType dtype : NON_FLOATING)
            check(failures, new Call("mergeadd", a, b.castTo(dtype)), floating);
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void pnormPoolOfNonFloatingInputIsTheRealNorm(Nd4jBackend backend) {
        DataType floating = Nd4j.defaultFloatingPointType();
        // [1, 4, 4, 4] is valid in either layout, so the case does not depend on the layout argument's reading
        INDArray input = Nd4j.linspace(1, 64, 64, DataType.DOUBLE).reshape(1, 4, 4, 4);
        long[] args = {2, 2, 2, 2, 0, 0, 1, 1, 0, 2, 0};
        List<String> failures = new ArrayList<>();
        for (DataType dtype : NON_FLOATING) {
            check(failures, new Call("pnormpool2d", input.castTo(dtype)).iArgs(args), floating);
            try {
                INDArray forward = new Call("pnormpool2d", input).iArgs(args).exec()[0];
                INDArray gradO = Nd4j.ones(floating, forward.shape()).muli(0.5);
                // the gradient takes the incoming gradient's floating type
                // pnormpool2d_bp takes its epsilon as tArg 0 (the forward op takes none)
                check(failures, new Call("pnormpool2d_bp", input.castTo(dtype), gradO).iArgs(args).tArgs(1e-8),
                        floating);
            } catch (RuntimeException e) {
                failures.add("pnormpool2d forward for the bp case: " + e);
            }
        }
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void preluConvertsNonFloatingInputAndAlpha(Nd4jBackend backend) {
        DataType floating = Nd4j.defaultFloatingPointType();
        INDArray x = Nd4j.createFromArray(new double[][]{{-2, -1}, {1, 2}, {3, -4}});
        INDArray alpha = Nd4j.createFromArray(new double[]{0.25, 0.5}).castTo(floating);
        INDArray integralAlpha = Nd4j.createFromArray(new double[]{2, 3});
        INDArray dLdO = Nd4j.createFromArray(new double[][]{{1, 2}, {3, 4}, {5, 6}}).castTo(floating);
        List<String> failures = new ArrayList<>();
        for (DataType dtype : NON_FLOATING) {
            // a non-floating input: the default floating output; an unsigned or bool cast keeps what it holds
            check(failures, new Call("prelu", x.castTo(dtype), alpha), floating);
            // a non-floating alpha beside a floating input: computes at the input's type
            check(failures, new Call("prelu", x.castTo(floating), integralAlpha.castTo(dtype)), floating);
            check(failures, new Call("prelu_bp", x.castTo(dtype), alpha, dLdO), floating, floating);
            check(failures, new Call("prelu_bp", x.castTo(floating), integralAlpha.castTo(dtype), dLdO),
                    floating, null);
        }
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void uniqueTakesBool(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(true, false, true, true);
        List<String> failures = new ArrayList<>();
        try {
            INDArray[] out = new Call("unique", x).exec();
            INDArray values = Nd4j.createFromArray(true, false);
            if (out[0].dataType() != DataType.BOOL || !out[0].equals(values))
                failures.add("unique(BOOL) values: " + out[0] + " vs " + values);
            if (!Arrays.equals(held(out[1]), new double[]{0, 1, 0, 0}))
                failures.add("unique(BOOL) indices: " + out[1]);
        } catch (RuntimeException e) {
            failures.add("unique(BOOL): " + e);
        }
        try {
            INDArray[] out = new Call("unique_with_counts", x).exec();
            if (out[0].dataType() != DataType.BOOL || !out[0].equals(Nd4j.createFromArray(true, false)))
                failures.add("unique_with_counts(BOOL) values: " + out[0]);
            if (!Arrays.equals(held(out[1]), new double[]{0, 1, 0, 0}))
                failures.add("unique_with_counts(BOOL) indices: " + out[1]);
            if (!Arrays.equals(held(out[2]), new double[]{3, 1}))
                failures.add("unique_with_counts(BOOL) counts: " + out[2]);
        } catch (RuntimeException e) {
            failures.add("unique_with_counts(BOOL): " + e);
        }
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void cropAndResizeTakesIntegerBoxes(Nd4jBackend backend) {
        DataType floating = Nd4j.defaultFloatingPointType();
        INDArray image = Nd4j.linspace(1, 16, 16, floating).reshape(1, 4, 4, 1);
        // the whole image (BOOL holds {0, 0, 1, 1} too)
        INDArray boxes = Nd4j.createFromArray(new double[][]{{0, 0, 1, 1}});
        INDArray boxIndexes = Nd4j.createFromArray(new int[]{0});
        INDArray size = Nd4j.createFromArray(new int[]{3, 3});
        List<String> failures = new ArrayList<>();
        for (DataType dtype : NON_FLOATING) {
            for (long method : new long[]{0, 1}) {
                Call call = new Call("crop_and_resize", image, boxes.castTo(dtype), boxIndexes, size).iArgs(method);
                // the reference keeps the image's own type and casts only the boxes
                String what = call.describe() + " method " + method;
                try {
                    INDArray out = call.exec()[0];
                    INDArray reference = new Call("crop_and_resize", image, boxes.castTo(floating), boxIndexes, size)
                            .iArgs(method).exec()[0];
                    if (out.dataType() != reference.dataType() || !out.equalsWithEps(reference, TOLERANCE))
                        failures.add(what + ": " + out + " vs " + reference);
                } catch (RuntimeException e) {
                    failures.add(what + ": " + e);
                }
            }
        }
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void nearestNeighbourResizeKeepsIntegerStorage(Nd4jBackend backend) {
        INDArray image = Nd4j.createFromArray(new double[]{1, 2, 3, 4}).reshape(1, 2, 2, 1);
        List<String> failures = new ArrayList<>();
        for (DataType dtype : INTEGERS)
            check(failures, new Call("resize_nearest_neighbor", image.castTo(dtype)).iArgs(4, 4), dtype);
        assertNoFailures(failures);
    }
}
