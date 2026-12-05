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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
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
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.api.ops.impl.shape.bp.ConcatBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.io.IOException;
import java.nio.ByteBuffer;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Gradient checks for concat with the axis carried as an integer input (the dynamic-axis
 * constructor, native isAxisInLastArr). The first-order cases differentiate
 * sum(w * concat(axis, x1, x2)) and exercise Concat.doDiff's dynamic branch, which must hand
 * concat_bp the layout [x1, x2, grad, axis] with the axis exactly once and last, and return one
 * gradient per Concat argument (including the zerosLike one for the axis itself). The second-order
 * case weights the outputs of the dynamic-axis ConcatBp, whose doDiff (the adjoint of the gradient
 * slicing) runs during the check. The axis is an INT32 constant, so it is excluded from the
 * numerical perturbation; the x values are distinct and the weights element-wise distinct so the
 * checked gradients cannot alias one another.
 */
@Tag(TagNames.SAMEDIFF)
@NativeTag
public class ConcatDynamicAxisGradientTest extends BaseNd4jTestWithBackends {

    private static final double[][] X1 = {
            {0.6, -0.4, 0.9},
            {1.1, -0.8, 0.5},
            {-0.5, 1.3, -0.9}
    };
    private static final double[][] X2 = {
            {0.7, 1.2, -0.6},
            {-0.4, 0.9, 1.1},
            {0.5, -0.3, 0.8}
    };

    // Weights for the [6,3] axis-0 output and the [3,6] axis-1 / axis-(-1) outputs.
    private static final double[][] W_AXIS0 = {
            {0.3, -0.5, 0.2},
            {0.6, 0.1, -0.4},
            {-0.2, 0.7, 0.5},
            {0.4, -0.3, 0.8},
            {-0.6, 0.2, 0.9},
            {0.1, 0.5, -0.7}
    };
    private static final double[][] W_AXIS1 = {
            {0.3, -0.5, 0.2, 0.6, 0.1, -0.4},
            {-0.2, 0.7, 0.5, 0.4, -0.3, 0.8},
            {-0.6, 0.2, 0.9, 0.1, 0.5, -0.7}
    };

    // Second-order: weights applied to the two gradient outputs of concat_bp, and the upstream
    // gradient the concat_bp slices.
    private static final double[][] W1_3X3 = {
            {0.4, -0.2, 0.6},
            {0.1, 0.5, -0.3},
            {-0.5, 0.7, 0.2}
    };
    private static final double[][] W2_3X3 = {
            {-0.3, 0.4, 0.1},
            {0.6, -0.5, 0.8},
            {0.2, 0.3, -0.6}
    };
    private static final double[][] G_3X6 = {
            {0.5, -0.4, 0.7, 0.2, -0.6, 0.3},
            {-0.3, 0.8, 0.1, -0.5, 0.4, 0.6},
            {0.9, -0.2, -0.7, 0.5, 0.1, -0.8}
    };

    // Three inputs of different sizes along the concat axis (2x3, 2x5, 2x4 -> [2,12]).
    private static final double[][] X1_2X3 = {
            {0.6, -0.4, 0.9},
            {1.1, -0.8, 0.5}
    };
    private static final double[][] X2_2X5 = {
            {0.7, 1.2, -0.6, 0.3, -0.9},
            {-0.4, 0.9, 1.1, -0.7, 0.4}
    };
    private static final double[][] X3_2X4 = {
            {0.2, -0.5, 0.8, 0.6},
            {-0.3, 0.7, -0.1, 0.9}
    };
    private static final double[][] W_2X12 = {
            {0.3, -0.5, 0.2, 0.6, 0.1, -0.4, 0.7, -0.2, 0.5, -0.6, 0.4, 0.8},
            {-0.1, 0.6, -0.7, 0.2, 0.9, 0.3, -0.5, 0.1, -0.8, 0.4, -0.3, 0.5}
    };

    private DataType initialType;

    @BeforeEach
    public void before() {
        initialType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    public void after() {
        Nd4j.setDataType(initialType);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void firstOrderAlongAxis0(Nd4jBackend backend) {
        assertTrue(GradCheckUtil.checkGradients(buildFirstOrder(0, W_AXIS0), null),
                "concat dynamic axis 0 first-order gradient check");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void firstOrderAlongAxis1(Nd4jBackend backend) {
        assertTrue(GradCheckUtil.checkGradients(buildFirstOrder(1, W_AXIS1), null),
                "concat dynamic axis 1 first-order gradient check");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void firstOrderAlongNegativeAxis(Nd4jBackend backend) {
        assertTrue(GradCheckUtil.checkGradients(buildFirstOrder(-1, W_AXIS1), null),
                "concat dynamic axis -1 first-order gradient check");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void secondOrderThroughConcatBp(Nd4jBackend backend) {
        assertTrue(GradCheckUtil.checkGradients(buildSecondOrder(), null),
                "concat dynamic axis second-order gradient check (ConcatBp.doDiff)");
    }

    /**
     * A deserialized ConcatBp carries only its arguments, so its dynamic-axis layout (bArg(0) and
     * the trailing axis input) must be restored from them for getNumOutputs and doDiff.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void secondOrderThroughConcatBpAfterFlatBuffersRoundTrip(Nd4jBackend backend) throws IOException {
        ByteBuffer serialized = buildSecondOrder().asFlatBuffers(false);
        SameDiff restored = SameDiff.fromFlatBuffers(serialized);
        assertTrue(GradCheckUtil.checkGradients(restored, null),
                "concat dynamic axis second-order gradient check after a FlatBuffers round trip");
    }

    private static SameDiff buildSecondOrder() {
        SameDiff sd = SameDiff.create();
        SDVariable x1 = sd.var("x1", Nd4j.create(X1));
        SDVariable x2 = sd.var("x2", Nd4j.create(X2));
        SDVariable gradOut = sd.var("gradOut", Nd4j.create(G_3X6));
        SDVariable axis = sd.constant("axis", Nd4j.createFromArray(1));
        //First-order concat gradient with the dynamic-axis layout [x1, x2, grad, axis]: the integer
        //axis input last. Its two outputs are the gradients of x1 and x2.
        SDVariable[] outs = new ConcatBp(sd, x1, x2, gradOut, axis).outputVariables();
        SDVariable loss = outs[0].mul(sd.var("w1", Nd4j.create(W1_3X3))).sum()
                .add(outs[1].mul(sd.var("w2", Nd4j.create(W2_3X3))).sum());
        loss.markAsLoss();
        return sd;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void threeInputsDifferentSizes(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable x1 = sd.var("x1", Nd4j.create(X1_2X3));
        SDVariable x2 = sd.var("x2", Nd4j.create(X2_2X5));
        SDVariable x3 = sd.var("x3", Nd4j.create(X3_2X4));
        SDVariable axis = sd.constant("axis", Nd4j.createFromArray(1));
        SDVariable out = new Concat(sd, axis, x1, x2, x3).outputVariable();
        out.mul(sd.var("w", Nd4j.create(W_2X12))).sum().markAsLoss();
        assertTrue(GradCheckUtil.checkGradients(sd, null),
                "concat dynamic axis, three inputs of different sizes, gradient check");
    }

    private static SameDiff buildFirstOrder(int axisValue, double[][] weights) {
        SameDiff sd = SameDiff.create();
        SDVariable x1 = sd.var("x1", Nd4j.create(X1));
        SDVariable x2 = sd.var("x2", Nd4j.create(X2));
        SDVariable axisVar = sd.constant("axis", Nd4j.createFromArray(axisValue));
        SDVariable out = new Concat(sd, axisVar, x1, x2).outputVariable();
        out.mul(sd.var("w", Nd4j.create(weights))).sum().markAsLoss();
        return sd;
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
