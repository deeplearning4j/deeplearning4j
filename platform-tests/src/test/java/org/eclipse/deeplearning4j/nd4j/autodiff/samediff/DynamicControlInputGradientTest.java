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
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.shape.Gather;
import org.nd4j.linalg.api.ops.impl.shape.Transpose;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TopK;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.Collections;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * gather, transpose and top_k each take their control value (axis, permutation, k) either as an iArg or as a tensor
 * input. The tensor wiring is differentiated on its own path: gather_bp reads the axis from its optional 4th input,
 * transpose undoes the permutation with its runtime inverse (reversing the dims is only right for the default
 * transpose), and top_k returns a zero gradient for k. Each tensor-wired gradient must equal the iArg-wired one (or the
 * closed form), and the forward outputs must agree too.
 */
@Tag(TagNames.SAMEDIFF)
@NativeTag
public class DynamicControlInputGradientTest extends BaseNd4jTestWithBackends {

    private static final long[] SHAPE = {3, 4, 5};

    private static INDArray input() {
        return Nd4j.linspace(DataType.DOUBLE, -2.0, 0.25, 60).reshape(SHAPE);
    }

    private static Map<String, INDArray> forwardAndGradient(SameDiff sd, SDVariable out, INDArray w) {
        out.mul(sd.constant("w", w)).sum().markAsLoss();
        INDArray forward = out.eval();
        INDArray grad = sd.calculateGradients(Collections.emptyMap(), "x").get("x");
        return Map.of("forward", forward, "grad", grad);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gatherWithAxisTensorDifferentiatesLikeAxisIArg(Nd4jBackend backend) {
        int[] indices = {2, 0, 2};
        for (int axis : new int[]{0, 1, 2, -1}) {
            int normalized = axis < 0 ? axis + SHAPE.length : axis;
            long[] outShape = SHAPE.clone();
            outShape[normalized] = indices.length;
            INDArray w = Nd4j.linspace(DataType.DOUBLE, 1.0, 1.0, ArrayUtil.prodLong(outShape)).reshape(outShape);

            SameDiff dynamic = SameDiff.create();
            SDVariable dx = dynamic.var("x", input());
            SDVariable dOut = new Gather(dynamic, dx, dynamic.constant(Nd4j.createFromArray(indices)),
                    dynamic.constant(Nd4j.scalar(axis))).outputVariable();
            Map<String, INDArray> actual = forwardAndGradient(dynamic, dOut, w);

            SameDiff fixed = SameDiff.create();
            SDVariable fx = fixed.var("x", input());
            SDVariable fOut = fixed.gather(fx, fixed.constant(Nd4j.createFromArray(indices)), axis);
            Map<String, INDArray> expected = forwardAndGradient(fixed, fOut, w);

            assertEquals(expected.get("forward"), actual.get("forward"), "gather forward, axis=" + axis);
            assertEquals(expected.get("grad"), actual.get("grad"), "gather gradient, axis=" + axis);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void transposeWithPermutationTensorDifferentiatesThroughTheInverse(Nd4jBackend backend) {
        for (long[] perm : new long[][]{{2, 0, 1}, {1, 2, 0}, {0, 2, 1}, {2, 1, 0}}) {
            long[] outShape = new long[SHAPE.length];
            for (int i = 0; i < perm.length; i++) {
                outShape[i] = SHAPE[(int) perm[i]];
            }
            INDArray w = Nd4j.linspace(DataType.DOUBLE, 1.0, 1.0, 60).reshape(outShape);

            SameDiff sd = SameDiff.create();
            SDVariable x = sd.var("x", input());
            SDVariable out = new Transpose(sd, x, sd.constant(Nd4j.createFromArray(perm))).outputVariable();
            Map<String, INDArray> actual = forwardAndGradient(sd, out, w);

            // d/dx sum(w * permute(x, p)) = permute(w, inverse(p))
            assertEquals(input().permute(perm).dup('c'), actual.get("forward"),
                    "transpose forward, perm=" + Arrays.toString(perm));
            assertEquals(w.permute(ArrayUtil.invertPermutation(perm)).dup('c'), actual.get("grad"),
                    "transpose gradient, perm=" + Arrays.toString(perm));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void topKWithKTensorDifferentiatesLikeKIArg(Nd4jBackend backend) {
        // Distinct values in a non-monotonic order, so the selected positions are unique and scattered
        INDArray x = Nd4j.linspace(DataType.DOUBLE, 0.0, 1.0, 40).reshape(4, 10).mul(7.0).fmod(40.0);
        for (int k : new int[]{1, 3, 10}) {
            INDArray w = Nd4j.linspace(DataType.DOUBLE, 1.0, 1.0, 4L * k).reshape(4, k);

            SameDiff dynamic = SameDiff.create();
            SDVariable dOut = new TopK(dynamic, dynamic.var("x", x.dup()), dynamic.constant(Nd4j.scalar(k)), true)
                    .outputVariables()[0];
            Map<String, INDArray> actual = forwardAndGradient(dynamic, dOut, w);

            SameDiff fixed = SameDiff.create();
            SDVariable fOut = new TopK(fixed, fixed.var("x", x.dup()), k, true).outputVariables()[0];
            Map<String, INDArray> expected = forwardAndGradient(fixed, fOut, w);

            assertEquals(expected.get("forward"), actual.get("forward"), "top_k forward, k=" + k);
            assertEquals(expected.get("grad"), actual.get("grad"), "top_k gradient, k=" + k);
        }
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
