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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByAvgNorm;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The operand form of clipbyavgnorm, clipByAvgNorm(x, clip, axes), runs and differentiates.
 * <ul>
 * <li>Its output and its gradient with respect to x equal the argument form's (the clip value as the floating point
 * argument of clipbyavgnorm and clipbyavgnorm_bp).</li>
 * <li>Its gradient with respect to the clip value is the closed form. A tensor whose average norm a = |x| / L (L its
 * element count) is above c is scaled to z = x * c / a, so dz/dc = x / a and, for the loss sum(w * z), dL/dc is the
 * sum over the clipped tensors of dot(w, x) * L / |x|. An unclipped tensor passes through and adds nothing.</li>
 * <li>The numerical gradient check passes for x and the clip value.</li>
 * </ul>
 * The tensors' average norms are fixed multiples of the clip value, well clear of it, so no perturbation of the check
 * moves a tensor across the clip boundary and no rounding in HALF changes which tensors are clipped.
 */
@Tag(TagNames.SAMEDIFF)
@NativeTag
public class ClipByAvgNormOperandFormTest extends BaseNd4jTestWithBackends {

    private static final int ROWS = 4;
    private static final int COLUMNS = 6;
    private static final double CLIP = 2.0;
    /** The rows' average norms as multiples of the clip value: rows 1 and 3 are clipped, rows 0 and 2 are not. */
    private static final double[] ROW_AVERAGE_NORMS = {0.6, 1.4, 0.8, 1.7};

    /** One configuration: a label, the axes (none: the whole array), and x's values in C order. */
    private static final class Case {
        final String label;
        final long[] axes;
        final double[] x;

        Case(String label, long[] axes, double[] x) {
            this.label = label;
            this.axes = axes;
            this.x = x;
        }
    }

    private static List<Case> cases() {
        List<Case> cases = new ArrayList<>();
        cases.add(new Case("axes [1]", new long[]{1}, rowsScaled()));
        cases.add(new Case("axes [], clipped", new long[0], wholeScaled(1.5)));
        cases.add(new Case("axes [], not clipped", new long[0], wholeScaled(0.5)));
        return cases;
    }

    /** DOUBLE: exact parity with the argument form, the closed-form dL/dclip, and the numerical gradient check. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void operandClipGradientCheck(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        double[] w = values(ROWS * COLUMNS, 4);
        for (Case c : cases()) {
            INDArray xArr = array(c.x, DataType.DOUBLE);
            INDArray wArr = array(w, DataType.DOUBLE);
            SameDiff sd = build(c.axes, xArr, wArr, Nd4j.scalar(DataType.DOUBLE, CLIP));

            compareExactly(failures, c.label + " forward", exec("clipbyavgnorm", c.axes, xArr),
                    sd.getVariable("z").eval());

            Map<String, INDArray> grads = sd.calculateGradients(null, "x", "clip");
            compareExactly(failures, c.label + " dL/dx", exec("clipbyavgnorm_bp", c.axes, xArr, wArr), grads.get("x"));

            double expected = expectedClipGradient(c.x, w, c.axes);
            double got = grads.get("clip").getDouble(0);
            if (Math.abs(got - expected) > 1e-12 * Math.max(1.0, Math.abs(expected))) {
                failures.add(c.label + " dL/dclip: expected " + expected + " got " + got);
            }

            if (!GradCheckUtil.checkGradients(sd, null)) {
                failures.add(c.label + ": numerical gradient check of x and the clip value failed");
            }
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    /**
     * HALF, FLOAT and DOUBLE: the operand form keeps x's type for its output and both gradients, matches the argument
     * form within the type's rounding, and its dL/dclip matches the closed form on the rounded values.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void operandClipGradientCheckOfEveryFloatType(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        double[] w = values(ROWS * COLUMNS, 4);
        for (DataType type : new DataType[]{DataType.HALF, DataType.FLOAT, DataType.DOUBLE}) {
            double tolerance = type == DataType.HALF ? 2e-2 : type == DataType.FLOAT ? 1e-5 : 1e-12;
            for (Case c : cases()) {
                String label = type + " " + c.label;
                INDArray xArr = array(c.x, type);
                INDArray wArr = array(w, type);
                SameDiff sd = build(c.axes, xArr, wArr, Nd4j.scalar(type, CLIP));

                INDArray z = sd.getVariable("z").eval();
                checkType(failures, label + " forward", type, z);
                compareClose(failures, label + " forward", exec("clipbyavgnorm", c.axes, xArr), z, tolerance);

                Map<String, INDArray> grads = sd.calculateGradients(null, "x", "clip");
                // multiply_bp (loss = sum(z * w)) widens narrow-float gradients to type.accumulator() (HALF -> FLOAT,
                // ADR-0166), and clipbyavgnorm_bp preserves its upstream gradO type; dL/dclip casts back to clip's type.
                checkType(failures, label + " dL/dx", type.accumulator(), grads.get("x"));
                checkType(failures, label + " dL/dclip", type, grads.get("clip"));
                compareClose(failures, label + " dL/dx", exec("clipbyavgnorm_bp", c.axes, xArr, wArr), grads.get("x"),
                        tolerance);

                double expected = expectedClipGradient(values(xArr), values(wArr), c.axes);
                double got = grads.get("clip").getDouble(0);
                if (Math.abs(got - expected) > tolerance * Math.max(1.0, Math.abs(expected))) {
                    failures.add(label + " dL/dclip: expected " + expected + " got " + got);
                }
            }
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    /** loss = sum(w * clipByAvgNorm(x, clip, axes)), the output named z, x and the clip value variables. */
    private static SameDiff build(long[] axes, INDArray xArr, INDArray wArr, INDArray clipArr) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", xArr);
        SDVariable clip = sd.var("clip", clipArr);
        SDVariable z = sd.updateVariableNameAndReference(new ClipByAvgNorm(sd, x, clip, axes).outputVariable(), "z");
        SDVariable loss = z.mul(sd.constant("w", wArr)).sum();
        loss.markAsLoss();
        return sd;
    }

    /** The argument form: the clip value as the floating point argument. */
    private static INDArray exec(String op, long[] axes, INDArray... inputs) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(inputs)
                .addFloatingPointArguments(CLIP);
        if (axes.length > 0) builder.addIntegerArguments(axes);
        return Nd4j.exec(builder.build())[0];
    }

    /** The sum over the clipped tensors of dot(w, x) * L / |x|. */
    private static double expectedClipGradient(double[] x, double[] w, long[] axes) {
        double sum = 0;
        for (int[] group : groups(axes)) {
            double norm2 = 0, dotWX = 0;
            for (int i : group) {
                norm2 += x[i] * x[i];
                dotWX += w[i] * x[i];
            }
            double average = Math.sqrt(norm2) / group.length;
            if (average > CLIP) sum += dotWX / average;
        }
        return sum;
    }

    /** The C-order positions of each tensor: one per row along axis 1, one for the whole array with no axes. */
    private static List<int[]> groups(long[] axes) {
        List<int[]> groups = new ArrayList<>();
        if (axes.length == 0) {
            int[] all = new int[ROWS * COLUMNS];
            for (int i = 0; i < all.length; i++) all[i] = i;
            groups.add(all);
            return groups;
        }
        for (int row = 0; row < ROWS; row++) {
            int[] group = new int[COLUMNS];
            for (int column = 0; column < COLUMNS; column++) group[column] = row * COLUMNS + column;
            groups.add(group);
        }
        return groups;
    }

    /** Values whose rows have the average norms ROW_AVERAGE_NORMS times the clip value. */
    private static double[] rowsScaled() {
        double[] x = values(ROWS * COLUMNS, 1);
        List<int[]> rows = groups(new long[]{1});
        for (int row = 0; row < ROWS; row++) scale(x, rows.get(row), ROW_AVERAGE_NORMS[row]);
        return x;
    }

    /** Values whose whole-array average norm is `multiple` times the clip value. */
    private static double[] wholeScaled(double multiple) {
        double[] x = values(ROWS * COLUMNS, 1);
        scale(x, groups(new long[0]).get(0), multiple);
        return x;
    }

    private static void scale(double[] x, int[] group, double multiple) {
        double norm2 = 0;
        for (int i : group) norm2 += x[i] * x[i];
        double factor = multiple * CLIP * group.length / Math.sqrt(norm2);
        for (int i : group) x[i] *= factor;
    }

    /** Neither zero nor repeating quickly: |value| in [0.4, 1.6], alternating in sign. */
    private static double[] values(int count, int seed) {
        double[] values = new double[count];
        for (int i = 0; i < count; i++) {
            double magnitude = 0.4 + ((i * 7 + seed * 13) % 13) / 10.0;
            values[i] = (i + seed) % 2 == 0 ? magnitude : -magnitude;
        }
        return values;
    }

    private static INDArray array(double[] values, DataType type) {
        return Nd4j.createFromArray(values).reshape('c', ROWS, COLUMNS).castTo(type);
    }

    private static double[] values(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static void checkType(List<String> failures, String what, DataType expected, INDArray actual) {
        if (actual.dataType() != expected) failures.add(what + ": type " + actual.dataType() + ", expected " + expected);
    }

    private static void compareExactly(List<String> failures, String what, INDArray expected, INDArray actual) {
        compareClose(failures, what, expected, actual, 0.0);
    }

    private static void compareClose(List<String> failures, String what, INDArray expected, INDArray actual,
                                     double relativeTolerance) {
        double[] e = values(expected);
        double[] a = values(actual);
        if (e.length != a.length) {
            failures.add(what + ": lengths " + e.length + "/" + a.length);
            return;
        }
        for (int i = 0; i < e.length; i++) {
            if (Math.abs(e[i] - a[i]) > relativeTolerance * (1 + Math.abs(e[i]))) {
                failures.add(what + ": first difference at " + i + ", expected " + e[i] + " got " + a[i]);
                return;
            }
        }
    }
}
