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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.ControlFlow;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Gradients through SameDiff control flow (ADR 0190). A while loop is differentiated as one frame: a history loop
 * records each iteration's loop variables, then a reverse loop applies the body's vector-Jacobian product from the
 * last iteration to the first. An if-condition's gradient reaches only the branch that ran. Every case is checked
 * against the closed-form chain rule and, independently, against a central finite difference of the loss, so a
 * wrong gradient rule cannot pass by matching itself.
 */
@Tag(TagNames.SAMEDIFF)
public class ControlFlowGradientTest {

    private static final double EPS = 1e-6;
    private static final double FD_TOLERANCE = 1e-5;
    private static final double EXACT_TOLERANCE = 1e-9;

    private static INDArray xValues() {
        return Nd4j.linspace(1, 6, 6, DataType.DOUBLE).reshape(2, 3);
    }

    private static INDArray wValues() {
        return Nd4j.create(new double[]{0.5, -1.5, 2.0, 1.25, -0.75, 1.1}, new long[]{2, 3});
    }

    private static Map<String, INDArray> placeholders(INDArray x, INDArray w) {
        Map<String, INDArray> ph = new HashMap<>();
        ph.put("x", x);
        if (w != null) ph.put("w", w);
        return ph;
    }

    private static double lossValue(SameDiff sd, Map<String, INDArray> ph) {
        return sd.output(ph, "loss").get("loss").getDouble(0);
    }

    /** Central finite difference of the loss with respect to placeholder {@code name}. */
    private static INDArray numericGradient(SameDiff sd, Map<String, INDArray> ph, String name) {
        INDArray base = ph.get(name);
        INDArray grad = Nd4j.create(DataType.DOUBLE, base.shape());
        for (long i = 0; i < base.length(); i++) {
            Map<String, INDArray> perturbed = new HashMap<>(ph);
            INDArray plus = base.dup();
            plus.putScalar(i, base.getDouble(i) + EPS);
            perturbed.put(name, plus);
            double lossPlus = lossValue(sd, perturbed);
            INDArray minus = base.dup();
            minus.putScalar(i, base.getDouble(i) - EPS);
            perturbed.put(name, minus);
            double lossMinus = lossValue(sd, perturbed);
            grad.putScalar(i, (lossPlus - lossMinus) / (2 * EPS));
        }
        return grad;
    }

    private static void assertClose(INDArray expected, INDArray actual, double tolerance, String what) {
        assertNotNull(actual, what + ": no gradient was computed");
        assertTrue(Arrays.equals(expected.shape(), actual.shape()),
                what + ": shape " + Arrays.toString(actual.shape()) + " != " + Arrays.toString(expected.shape()));
        double maxDiff = Transforms.abs(expected.sub(actual.castTo(DataType.DOUBLE))).maxNumber().doubleValue();
        assertTrue(maxDiff <= tolerance, what + ": max |expected - actual| = " + maxDiff + " > " + tolerance
                + "\nexpected " + expected + "\nactual   " + actual);
    }

    /** Checks the analytic gradients, then the computed ones against a finite difference of the loss. */
    private static void assertGradients(SameDiff sd, Map<String, INDArray> ph, Map<String, INDArray> analytic) {
        List<String> names = Arrays.asList(analytic.keySet().toArray(new String[0]));
        Map<String, INDArray> grads = sd.calculateGradients(ph, names);
        for (String name : names) {
            assertClose(analytic.get(name), grads.get(name), EXACT_TOLERANCE, "d(loss)/d(" + name + ") vs chain rule");
            assertClose(numericGradient(sd, ph, name), grads.get(name), FD_TOLERANCE,
                    "d(loss)/d(" + name + ") vs finite difference");
        }
    }

    @Test
    @DisplayName("while loop: gradients of the initial value and of a loop invariant")
    public void testWhileLoopGradient() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2, 3);
        SDVariable w = sd.placeHolder("w", DataType.DOUBLE, 2, 3);
        // v(k+1) = v(k) * w, three times: v = x * w^3
        SDVariable[] out = sd.whileLoop(new SDVariable[]{sd.constant(0.0), x},
                (s, v) -> v[0].lt(3.0),
                (s, v) -> new SDVariable[]{v[0].add(1.0), v[1].mul(w)});
        out[1].sum("loss").markAsLoss();

        INDArray xv = xValues();
        INDArray wv = wValues();
        Map<String, INDArray> analytic = new HashMap<>();
        analytic.put("x", Transforms.pow(wv, 3, true));
        analytic.put("w", xv.mul(Transforms.pow(wv, 2, true)).mul(3.0));
        assertGradients(sd, placeholders(xv, wv), analytic);
    }

    @Test
    @DisplayName("while loop with an integer counter and a trainable invariant")
    public void testWhileLoopIntegerCounterTrainableInvariant() {
        SameDiff sd = SameDiff.create();
        INDArray wv = wValues();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2, 3);
        SDVariable w = sd.var("w", wv.dup());
        SDVariable[] out = sd.whileLoop(new SDVariable[]{sd.constant(Nd4j.scalar(0)), x},
                (s, v) -> v[0].lt(3),
                (s, v) -> new SDVariable[]{v[0].add(1), v[1].mul(w).add(1.0)});
        out[1].sum("loss").markAsLoss();

        // v1 = x w + 1, v2 = x w^2 + w + 1, v3 = x w^3 + w^2 + w + 1
        INDArray xv = xValues();
        Map<String, INDArray> grads = sd.calculateGradients(placeholders(xv, null), Arrays.asList("x", "w"));
        assertClose(Transforms.pow(wv, 3, true), grads.get("x"), EXACT_TOLERANCE, "d(loss)/d(x)");
        INDArray dw = xv.mul(Transforms.pow(wv, 2, true)).mul(3.0).add(wv.mul(2.0)).add(1.0);
        assertClose(dw, grads.get("w"), EXACT_TOLERANCE, "d(loss)/d(w)");
    }

    @Test
    @DisplayName("while loop that never iterates: identity for the initial value, zero for the invariant")
    public void testWhileLoopZeroIterations() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2, 3);
        SDVariable w = sd.placeHolder("w", DataType.DOUBLE, 2, 3);
        SDVariable[] out = sd.whileLoop(new SDVariable[]{sd.constant(5.0), x},
                (s, v) -> v[0].lt(3.0),
                (s, v) -> new SDVariable[]{v[0].add(1.0), v[1].mul(w)});
        out[1].sum("loss").markAsLoss();

        Map<String, INDArray> analytic = new HashMap<>();
        analytic.put("x", Nd4j.ones(DataType.DOUBLE, 2, 3));
        analytic.put("w", Nd4j.zeros(DataType.DOUBLE, 2, 3));
        assertGradients(sd, placeholders(xValues(), wValues()), analytic);
    }

    @Test
    @DisplayName("while loop whose trip count depends on the data")
    public void testWhileLoopDataDependentTripCount() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2, 3);
        SDVariable[] out = sd.whileLoop(new SDVariable[]{x},
                (s, v) -> v[0].sum().lt(100.0),
                (s, v) -> new SDVariable[]{v[0].mul(2.0)});
        out[0].sum("loss").markAsLoss();

        // sum(x) = 21 -> 42 -> 84 -> 168: three doublings, v = 8 x
        Map<String, INDArray> analytic = new HashMap<>();
        analytic.put("x", Nd4j.valueArrayOf(new long[]{2, 3}, 8.0, DataType.DOUBLE));
        assertGradients(sd, placeholders(xValues(), null), analytic);
    }

    @Test
    @DisplayName("nested while loops: the inner loop is differentiated inside the outer body's gradient")
    public void testNestedWhileLoopGradient() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2, 3);
        SDVariable w = sd.placeHolder("w", DataType.DOUBLE, 2, 3);
        SDVariable[] out = sd.whileLoop(new SDVariable[]{sd.constant(0.0), x},
                (s, v) -> v[0].lt(2.0),
                (s, v) -> {
                    SDVariable[] inner = s.whileLoop(new SDVariable[]{s.constant(0.0), v[1]},
                            (s2, u) -> u[0].lt(2.0),
                            (s2, u) -> new SDVariable[]{u[0].add(1.0), u[1].mul(w)});
                    return new SDVariable[]{v[0].add(1.0), inner[1]};
                });
        out[1].sum("loss").markAsLoss();

        // v = x * w^4
        INDArray xv = xValues();
        INDArray wv = wValues();
        Map<String, INDArray> analytic = new HashMap<>();
        analytic.put("x", Transforms.pow(wv, 4, true));
        analytic.put("w", xv.mul(Transforms.pow(wv, 3, true)).mul(4.0));
        assertGradients(sd, placeholders(xv, wv), analytic);
    }

    private static SameDiff ifGraph(boolean falseBranchReadsW) {
        SameDiff sd = SameDiff.create();
        SDVariable pred = sd.placeHolder("pred", DataType.BOOL);
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2, 3);
        SDVariable w = sd.placeHolder("w", DataType.DOUBLE, 2, 3);
        SDVariable y = ControlFlow.ifCond(sd, "y", "branch",
                s -> pred,
                s -> s.math.mul(x, w),
                s -> falseBranchReadsW ? s.math.mul(x, s.constant(10.0)).add(w) : s.math.mul(x, s.constant(3.0)));
        y.sum("loss").markAsLoss();
        return sd;
    }

    private static Map<String, INDArray> ifPlaceholders(boolean pred) {
        Map<String, INDArray> ph = placeholders(xValues(), wValues());
        ph.put("pred", Nd4j.scalar(pred));
        return ph;
    }

    @Test
    @DisplayName("if condition: the gradient follows the branch that ran")
    public void testIfCondGradientFollowsTakenBranch() {
        SameDiff sd = ifGraph(true);

        Map<String, INDArray> whenTrue = new HashMap<>();
        whenTrue.put("x", wValues());
        whenTrue.put("w", xValues());
        assertGradients(sd, ifPlaceholders(true), whenTrue);

        Map<String, INDArray> whenFalse = new HashMap<>();
        whenFalse.put("x", Nd4j.valueArrayOf(new long[]{2, 3}, 10.0, DataType.DOUBLE));
        whenFalse.put("w", Nd4j.ones(DataType.DOUBLE, 2, 3));
        assertGradients(sd, ifPlaceholders(false), whenFalse);
    }

    @Test
    @DisplayName("if condition: a value the taken branch does not read gets a zero gradient")
    public void testIfCondGradientOfValueUnreadByTakenBranch() {
        SameDiff sd = ifGraph(false);

        Map<String, INDArray> whenFalse = new HashMap<>();
        whenFalse.put("x", Nd4j.valueArrayOf(new long[]{2, 3}, 3.0, DataType.DOUBLE));
        whenFalse.put("w", Nd4j.zeros(DataType.DOUBLE, 2, 3));
        assertGradients(sd, ifPlaceholders(false), whenFalse);

        Map<String, INDArray> whenTrue = new HashMap<>();
        whenTrue.put("x", wValues());
        whenTrue.put("w", xValues());
        assertGradients(sd, ifPlaceholders(true), whenTrue);
    }

    @Test
    @DisplayName("loss reading a loop variable whose exit the loss does not depend on directly")
    public void testWhileLoopLossOnOneOfTwoFloatLoopVariables() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2, 3);
        SDVariable w = sd.placeHolder("w", DataType.DOUBLE, 2, 3);
        // a(k+1) = a(k) * w, b(k+1) = b(k) + a(k): after 2 iterations b = x + x w; the loss reads only b
        SDVariable[] out = sd.whileLoop(new SDVariable[]{sd.constant(0.0), x, x.mul(0.0)},
                (s, v) -> v[0].lt(2.0),
                (s, v) -> new SDVariable[]{v[0].add(1.0), v[1].mul(w), v[2].add(v[1])});
        out[2].sum("loss").markAsLoss();

        INDArray xv = xValues();
        INDArray wv = wValues();
        Map<String, INDArray> analytic = new HashMap<>();
        analytic.put("x", wv.add(1.0));
        analytic.put("w", xv.dup());
        assertGradients(sd, placeholders(xv, wv), analytic);
    }
}
