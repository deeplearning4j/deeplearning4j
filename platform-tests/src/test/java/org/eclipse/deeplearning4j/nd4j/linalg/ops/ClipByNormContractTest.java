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
import java.util.Random;
import java.util.TreeSet;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * clipbynorm, clipbyavgnorm and their backprops have one native contract on every backend.
 * <ul>
 * <li>The axes are canonical: negatives wrap, repeats collapse, order does not matter, and no axes means every axis.
 * {1, 1} at rank 2 is axis 1, not a global norm.</li>
 * <li>The norm and the dot product of each tensor are ONE reduction along those axes: the backend's own
 * norm2(axes) and sum(x * gradO, axes).</li>
 * <li>The forward scales in the DOUBLE_OR_FLOAT32 accumulator: z = T(AccT(x) * AccT(clip / a)), with
 * a = AccT(norm) or AccT(norm) / AccT(n).</li>
 * <li>The backprop runs in T: (clip / a) * (gradO - (x * dot) / (norm * norm)), each operation rounded to T, with
 * a = T(AccT(norm) / AccT(n)) for the average norm.</li>
 * <li>Mixed types: the backprop is computed in the type-promotion join of the input's, the gradient's and gradI's
 * types (no operand is narrowed) and rounded into gradI's type once.</li>
 * <li>clipbynorm_bp takes an operand clip from input 2 (input 1 is the gradient).</li>
 * <li>clipbynorm takes operand axes from input 2.</li>
 * </ul>
 * Every element is compared bit for bit against that composition, with the elementwise steps emulated in double and
 * rounded where the native code rounds.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class ClipByNormContractTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.FLOAT16, DataType.BFLOAT16};

    /** {shape, axes as given}: any order, repeats, negatives; none means every axis. */
    private static final long[][][] CASES = {
            {{4, 33}, {1}},
            {{3, 300}, {1}},
            {{2, 5000}, {1}},
            {{33, 4}, {0}},
            {{300, 3}, {0}},
            {{5000, 2}, {0}},
            {{4, 33}, {}},
            {{4, 33}, {0, 1}},
            {{2, 5000}, {1, 0}},
            {{4, 33}, {1, 1}},
            {{33, 4}, {0, 0}},
            {{4, 33}, {-1}},
            {{3, 4, 25}, {-3, 2}},
            {{3, 4, 25}, {-2}},
            {{300}, {0}},
            {{300}, {}},
    };

    // ------------------------------------------------------------------------------------------------ rounding

    /** Round to nearest even at the given significand precision, with gradual underflow and overflow to infinity. */
    private static double roundTo(double v, int precision, int minExponent, int maxExponent) {
        if (v == 0 || Double.isNaN(v) || Double.isInfinite(v)) return v;
        int exponent = Math.max(Math.getExponent(v), minExponent);
        double quantum = Math.scalb(1.0, exponent - (precision - 1));
        double rounded = Math.rint(v / quantum) * quantum;
        return Math.abs(rounded) >= Math.scalb(1.0, maxExponent + 1) ? Math.copySign(Double.POSITIVE_INFINITY, v)
                : rounded;
    }

    /** v rounded to the storage type T. */
    private static double toT(double v, DataType type) {
        switch (type) {
            case DOUBLE: return v;
            case FLOAT: return (float) v;
            case HALF: return roundTo(v, 11, -14, 15);
            case BFLOAT16: return roundTo(v, 8, -126, 127);
            default: throw new IllegalArgumentException("not a floating type: " + type);
        }
    }

    /** v rounded to the DOUBLE_OR_FLOAT32 accumulator of T. */
    private static double toAcc(double v, DataType type) {
        return type == DataType.DOUBLE ? v : (double) (float) v;
    }

    // ------------------------------------------------------------------------------------------------ helpers

    private static long[] canonical(long[] given, int rank) {
        TreeSet<Long> axes = new TreeSet<>();
        for (long axis : given) axes.add(axis < 0 ? axis + rank : axis);
        if (axes.isEmpty()) for (long axis = 0; axis < rank; axis++) axes.add(axis);
        long[] out = new long[axes.size()];
        int i = 0;
        for (long axis : axes) out[i++] = axis;
        return out;
    }

    /** For every element (C order), the index of its tensor in the keepDims reduction (C order). */
    private static int[] tensorOf(long[] shape, long[] axes) {
        int rank = shape.length;
        boolean[] reduced = new boolean[rank];
        for (long axis : axes) reduced[(int) axis] = true;
        long[] stride = new long[rank];
        long s = 1;
        for (int d = rank - 1; d >= 0; d--) {
            stride[d] = s;
            s *= reduced[d] ? 1 : shape[d];
        }
        int length = 1;
        for (long extent : shape) length *= (int) extent;
        int[] tensor = new int[length];
        for (int i = 0; i < length; i++) {
            long rest = i;
            long t = 0;
            for (int d = rank - 1; d >= 0; d--) {
                long coordinate = rest % shape[d];
                rest /= shape[d];
                if (!reduced[d]) t += coordinate * stride[d];
            }
            tensor[i] = (int) t;
        }
        return tensor;
    }

    private static long tensorLength(long[] shape, long[] axes) {
        long n = 1;
        for (long axis : axes) n *= shape[(int) axis];
        return n;
    }

    private static INDArray norm2(INDArray x, long[] axes) {
        return axes.length == x.rank() ? x.norm2() : x.norm2(true, axes);
    }

    private static INDArray sum(INDArray x, long[] axes) {
        return axes.length == x.rank() ? x.sum() : x.sum(true, axes);
    }

    private static double[] values(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static INDArray gaussian(Random rnd, DataType type, long... shape) {
        int n = 1;
        for (long extent : shape) n *= (int) extent;
        double[] v = new double[n];
        for (int i = 0; i < n; i++) v[i] = rnd.nextGaussian();
        return Nd4j.createFromArray(v).reshape(shape).castTo(type);
    }

    /** Runs an op with an optional floating point clip argument (null: none) and optional axes arguments. */
    private static INDArray exec(String op, Double clip, long[] axes, INDArray... inputs) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(inputs);
        if (clip != null) builder.addFloatingPointArguments(clip);
        if (axes.length > 0) builder.addIntegerArguments(axes);
        return Nd4j.exec(builder.build())[0];
    }

    /** The norm every tensor is compared with: the plain norm, or the norm over the tensor length. */
    private static double[] comparedNorms(double[] norms, boolean average, long n) {
        double[] a = new double[norms.length];
        for (int t = 0; t < norms.length; t++) a[t] = average ? norms[t] / n : norms[t];
        return a;
    }

    /** A clip value in T that clips some tensors and not others (half the norm when there is one tensor). */
    private static double clipFor(double[] compared, DataType type) {
        double[] sorted = compared.clone();
        Arrays.sort(sorted);
        return toT(sorted.length == 1 ? 0.5 * sorted[0] : sorted[sorted.length / 2], type);
    }

    private static boolean same(double expected, double actual) {
        return expected == actual || (Double.isNaN(expected) && Double.isNaN(actual));
    }

    private static void compare(List<String> failures, String what, double[] expected, INDArray actual) {
        double[] got = values(actual);
        if (got.length != expected.length) {
            failures.add(what + ": length " + got.length + ", expected " + expected.length);
            return;
        }
        int bad = 0;
        int first = -1;
        for (int i = 0; i < expected.length; i++) {
            if (!same(expected[i], got[i])) {
                if (first < 0) first = i;
                bad++;
            }
        }
        if (bad > 0)
            failures.add(what + ": " + bad + "/" + expected.length + " elements differ, first at " + first
                    + " expected " + expected[first] + " got " + got[first]);
    }

    private static String describe(String op, DataType type, long[] shape, long[] axes) {
        return op + " " + type + " shape " + Arrays.toString(shape) + " axes " + Arrays.toString(axes);
    }

    // ------------------------------------------------------------------------------------------------ tests

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void forwardMatchesTheCanonicalComposition(Nd4jBackend backend) {
        Random rnd = new Random(20261126L);
        List<String> failures = new ArrayList<>();
        for (long[][] c : CASES) {
            long[] shape = c[0];
            long[] axes = canonical(c[1], shape.length);
            int[] tensor = tensorOf(shape, axes);
            long n = tensorLength(shape, axes);
            for (DataType type : FLOATS) {
                INDArray x = gaussian(rnd, type, shape);
                double[] xs = values(x);
                double[] norms = values(norm2(x, axes));
                for (boolean average : new boolean[]{false, true}) {
                    String op = average ? "clipbyavgnorm" : "clipbynorm";
                    double[] compared = new double[norms.length];
                    for (int t = 0; t < norms.length; t++)
                        compared[t] = average ? toAcc(norms[t] / n, type) : norms[t];
                    double clip = clipFor(compared, type);
                    double[] expected = new double[xs.length];
                    for (int i = 0; i < xs.length; i++) {
                        double a = compared[tensor[i]];
                        expected[i] = a > clip ? toT(toAcc(xs[i] * toAcc(clip / a, type), type), type) : xs[i];
                    }
                    INDArray z = exec(op, clip, c[1], x);
                    compare(failures, describe(op, type, shape, c[1]), expected, z);
                }
            }
        }
        assertTrue(failures.isEmpty(), failures.size() + " forward cases differ:\n" + String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void backwardMatchesTheCanonicalComposition(Nd4jBackend backend) {
        Random rnd = new Random(20261127L);
        List<String> failures = new ArrayList<>();
        for (long[][] c : CASES) {
            long[] shape = c[0];
            long[] axes = canonical(c[1], shape.length);
            int[] tensor = tensorOf(shape, axes);
            long n = tensorLength(shape, axes);
            for (DataType type : FLOATS) {
                INDArray x = gaussian(rnd, type, shape);
                INDArray g = gaussian(rnd, type, shape);
                double[] xs = values(x);
                double[] gs = values(g);
                double[] norms = values(norm2(x, axes));
                double[] dots = values(sum(x.mul(g), axes));
                for (boolean average : new boolean[]{false, true}) {
                    String op = average ? "clipbyavgnorm_bp" : "clipbynorm_bp";
                    double[] compared = new double[norms.length];
                    for (int t = 0; t < norms.length; t++)
                        compared[t] = average ? toT(toAcc(norms[t] / n, type), type) : norms[t];
                    double clip = clipFor(compared, type);
                    double[] expected = new double[xs.length];
                    for (int i = 0; i < xs.length; i++) {
                        int t = tensor[i];
                        double a = compared[t];
                        if (a > clip) {
                            double scale = toT(clip / a, type);
                            double squared = toT(norms[t] * norms[t], type);
                            double along = toT(toT(xs[i] * dots[t], type) / squared, type);
                            expected[i] = toT(scale * toT(gs[i] - along, type), type);
                        } else {
                            expected[i] = gs[i];
                        }
                    }
                    INDArray gradI = exec(op, clip, c[1], x, g);
                    compare(failures, describe(op, type, shape, c[1]), expected, gradI);
                }
            }
        }
        assertTrue(failures.isEmpty(), failures.size() + " backward cases differ:\n" + String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mixedTypesComputeInTheJoinAndRoundOnce(Nd4jBackend backend) {
        // {input type, gradient type, their join with gradI's type (gradI takes the gradient's type)}
        DataType[][] pairs = {
                {DataType.DOUBLE, DataType.FLOAT, DataType.DOUBLE},
                {DataType.FLOAT16, DataType.BFLOAT16, DataType.FLOAT},
                {DataType.FLOAT, DataType.FLOAT16, DataType.FLOAT},
        };
        long[][][] cases = {{{4, 33}, {1}}, {{33, 4}, {0}}, {{2, 5000}, {1}}, {{4, 33}, {}}};
        Random rnd = new Random(20261128L);
        List<String> failures = new ArrayList<>();
        for (DataType[] pair : pairs) {
            DataType xType = pair[0];
            DataType gType = pair[1];
            DataType join = pair[2];
            for (long[][] c : cases) {
                long[] shape = c[0];
                long[] axes = canonical(c[1], shape.length);
                int[] tensor = tensorOf(shape, axes);
                long n = tensorLength(shape, axes);
                INDArray x = gaussian(rnd, xType, shape);
                INDArray g = gaussian(rnd, gType, shape);
                INDArray xJoin = x.castTo(join);
                INDArray gJoin = g.castTo(join);
                double[] xs = values(xJoin);
                double[] gs = values(gJoin);
                double[] norms = values(norm2(xJoin, axes));
                double[] dots = values(sum(xJoin.mul(gJoin), axes));
                for (boolean average : new boolean[]{false, true}) {
                    String op = average ? "clipbyavgnorm_bp" : "clipbynorm_bp";
                    double[] compared = new double[norms.length];
                    for (int t = 0; t < norms.length; t++)
                        compared[t] = average ? toT(toAcc(norms[t] / n, join), join) : norms[t];
                    // the op reads its clip argument in gradI's type: pre-rounded there, it is exact in the join
                    double clip = toT(clipFor(compared, join), gType);
                    double[] expected = new double[xs.length];
                    for (int i = 0; i < xs.length; i++) {
                        int t = tensor[i];
                        double a = compared[t];
                        double e;
                        if (a > clip) {
                            double scale = toT(clip / a, join);
                            double squared = toT(norms[t] * norms[t], join);
                            double along = toT(toT(xs[i] * dots[t], join) / squared, join);
                            e = toT(scale * toT(gs[i] - along, join), join);
                        } else {
                            e = gs[i];
                        }
                        expected[i] = toT(e, gType);
                    }
                    INDArray gradI = exec(op, clip, c[1], x, g);
                    if (gradI.dataType() != gType)
                        failures.add(op + " x " + xType + " gradO " + gType + ": gradI is " + gradI.dataType());
                    compare(failures, op + " x " + xType + " gradO " + gType + " (join " + join + ") shape "
                            + Arrays.toString(shape) + " axes " + Arrays.toString(c[1]), expected, gradI);
                }
            }
        }
        assertTrue(failures.isEmpty(), failures.size() + " mixed-type cases differ:\n" + String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void backpropReadsTheClipOperand(Nd4jBackend backend) {
        Random rnd = new Random(11L);
        long[] shape = {2, 33};
        long[] axes = {1};
        INDArray x = gaussian(rnd, DataType.FLOAT, shape);
        INDArray g = gaussian(rnd, DataType.FLOAT, shape);
        // Read as the clip value, the first gradient element would leave every row unclipped.
        g.putScalar(0, 1000.0);
        double[] norms = values(x.norm2(true, axes));
        List<String> failures = new ArrayList<>();
        for (boolean average : new boolean[]{false, true}) {
            String op = average ? "clipbyavgnorm_bp" : "clipbynorm_bp";
            double[] compared = comparedNorms(norms, average, shape[1]);
            double smallest = Math.min(compared[0], compared[1]);
            double clip = toT(0.5 * smallest, DataType.FLOAT);
            INDArray fromArgument = exec(op, clip, axes, x, g);
            INDArray fromOperand = exec(op, null, axes, x, g, Nd4j.scalar(DataType.FLOAT, (float) clip));
            if (Arrays.equals(values(fromArgument), values(g)))
                failures.add(op + ": the clip argument clipped nothing (the case does not discriminate)");
            compare(failures, op + " clip operand (input 2) vs clip argument", values(fromArgument), fromOperand);
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void dimensionsOperandSelectsTheAxes(Nd4jBackend backend) {
        Random rnd = new Random(13L);
        long[] shape = {4, 33};
        INDArray x = gaussian(rnd, DataType.FLOAT, shape);
        List<String> failures = new ArrayList<>();
        for (long axis : new long[]{0, 1, -1}) {
            long[] axes = {axis};
            double[] norms = values(x.norm2(true, canonical(axes, 2)));
            double clip = clipFor(norms, DataType.FLOAT);
            INDArray fromArguments = exec("clipbynorm", clip, axes, x);
            INDArray fromOperands = exec("clipbynorm", null, new long[0], x,
                    Nd4j.scalar(DataType.FLOAT, (float) clip), Nd4j.createFromArray(axes));
            compare(failures, "clipbynorm axes operand (input 2) " + Arrays.toString(axes) + " vs axes arguments",
                    values(fromArguments), fromOperands);
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }
}
