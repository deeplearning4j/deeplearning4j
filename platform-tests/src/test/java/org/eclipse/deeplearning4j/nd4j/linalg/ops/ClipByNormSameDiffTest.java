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
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByNormBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The SameDiff operand form of clipbynorm, clipByNorm(x, clip, axes), runs and differentiates.
 * <ul>
 * <li>Its output equals the arguments form's.</li>
 * <li>Its gradient with respect to x is the backward op's.</li>
 * <li>Its gradient with respect to the clip value is sum over the clipped tensors of dot(dL/dz, x) / |x|.</li>
 * <li>The backward op's declared output type is the gradient's, as the native shape function gives it.</li>
 * </ul>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class ClipByNormSameDiffTest extends BaseNd4jTestWithBackends {

    private static INDArray gaussian(Random rnd, DataType type, long... shape) {
        int n = 1;
        for (long extent : shape) n *= (int) extent;
        double[] v = new double[n];
        for (int i = 0; i < n; i++) v[i] = rnd.nextGaussian();
        return Nd4j.createFromArray(v).reshape(shape).castTo(type);
    }

    private static double[] values(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static INDArray exec(String op, double clip, long[] axes, INDArray... inputs) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(inputs)
                .addFloatingPointArguments(clip);
        if (axes.length > 0) builder.addIntegerArguments(axes);
        return Nd4j.exec(builder.build())[0];
    }

    private static void compareExactly(List<String> failures, String what, INDArray expected, INDArray actual) {
        double[] e = values(expected);
        double[] a = values(actual);
        if (!Arrays.equals(e, a)) {
            int first = 0;
            while (first < Math.min(e.length, a.length) && e[first] == a[first]) first++;
            failures.add(what + ": differs (lengths " + e.length + "/" + a.length + "), first at " + first);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void threeArgumentFormForwardAndGradients(Nd4jBackend backend) {
        Random rnd = new Random(23L);
        long[] shape = {4, 33};
        List<String> failures = new ArrayList<>();
        for (long[] axes : new long[][]{{1}, {0}, {0, 1}}) {
            INDArray xArr = gaussian(rnd, DataType.DOUBLE, shape);
            INDArray w = gaussian(rnd, DataType.DOUBLE, shape);
            INDArray normArr = axes.length == 2 ? xArr.norm2() : xArr.norm2(true, axes);
            double[] norms = values(normArr);
            double[] sorted = norms.clone();
            Arrays.sort(sorted);
            double clip = sorted.length == 1 ? 0.5 * sorted[0] : sorted[sorted.length / 2];

            SameDiff sd = SameDiff.create();
            SDVariable x = sd.var("x", xArr);
            SDVariable c = sd.var("clip", Nd4j.scalar(DataType.DOUBLE, clip));
            SDVariable dims = sd.constant("dims", Nd4j.createFromArray(axes));
            SDVariable z = sd.clipByNorm(x, c, dims);
            SDVariable loss = z.mul(sd.constant("w", w)).sum();
            loss.markAsLoss();

            String label = "axes " + Arrays.toString(axes);
            compareExactly(failures, label + " forward", exec("clipbynorm", clip, axes, xArr), z.eval());

            Map<String, INDArray> grads = sd.calculateGradients(null, "x", "clip");
            compareExactly(failures, label + " dL/dx", exec("clipbynorm_bp", clip, axes, xArr, w), grads.get("x"));

            // dL/dclip = sum over the clipped tensors of dot(w, x) / |x|
            INDArray dotArr = axes.length == 2 ? xArr.mul(w).sum() : xArr.mul(w).sum(true, axes);
            double[] dots = values(dotArr);
            double expectedClip = 0;
            for (int t = 0; t < norms.length; t++) if (norms[t] > clip) expectedClip += dots[t] / norms[t];
            double gotClip = grads.get("clip").getDouble(0);
            if (Math.abs(gotClip - expectedClip) > 1e-12 * Math.max(1.0, Math.abs(expectedClip)))
                failures.add(label + " dL/dclip: expected " + expectedClip + " got " + gotClip);
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void backpropOutputTypeIsTheGradientsType(Nd4jBackend backend) {
        Random rnd = new Random(29L);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", gaussian(rnd, DataType.DOUBLE, 4, 33));
        SDVariable eps = sd.var("eps", gaussian(rnd, DataType.FLOAT, 4, 33));
        SDVariable gradI = new ClipByNormBp(sd, x, eps, 1.0, 1L).outputVariable();
        assertEquals(DataType.FLOAT, gradI.dataType(), "declared type of clipbynorm_bp's output");
        assertEquals(DataType.FLOAT, gradI.eval().dataType(), "type of clipbynorm_bp's output");
    }
}
