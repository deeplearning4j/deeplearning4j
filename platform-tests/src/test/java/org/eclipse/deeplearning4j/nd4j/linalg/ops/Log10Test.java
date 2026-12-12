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
import org.nd4j.autodiff.validation.OpValidation;
import org.nd4j.autodiff.validation.TestCase;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.Log10;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Log10 is each element's base-10 logarithm evaluated in double and narrowed once to the input's type, with no zero
 * guard: log10(0) is -infinity and a negative element is NaN. Five HALF codes (0.2362060546875, 0.2490234375,
 * 126.0625, 2976, 11496) have a binary32 log10 on a HALF rounding midpoint, so a float evaluation rounded again to
 * HALF differs from the once-narrowed double there.
 */
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
@NativeTag
public class Log10Test extends BaseNd4jTestWithBackends {

    private static final double[] POINTS = {1e-300, 1e-7, 0.001, 0.2362060546875, 0.2490234375, 0.5, 1, 2, 3, 7.75,
            10, 100, 126.0625, 2976, 11496, 65504, 1e20, 1e300};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void matchesJavaLog10InDouble(Nd4jBackend backend) {
        INDArray out = Nd4j.exec(new Log10(Nd4j.createFromArray(POINTS)))[0];
        assertEquals(DataType.DOUBLE, out.dataType());
        for (int i = 0; i < POINTS.length; i++) {
            double expected = Math.log10(POINTS[i]);
            assertEquals(expected, out.getDouble(i), 1e-15 * Math.abs(expected) + 1e-300, "log10(" + POINTS[i] + ")");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void zeroIsMinusInfinityAndNegativesAreNaN(Nd4jBackend backend) {
        INDArray out = Nd4j.exec(new Log10(Nd4j.createFromArray(0.0, -1.0, -1e-300, Double.NaN)))[0];
        assertEquals(Double.NEGATIVE_INFINITY, out.getDouble(0), 0.0, "log10(0)");
        assertTrue(Double.isNaN(out.getDouble(1)), "log10(-1)");
        assertTrue(Double.isNaN(out.getDouble(2)), "log10(-1e-300)");
        assertTrue(Double.isNaN(out.getDouble(3)), "log10(NaN)");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void narrowsTheDoubleValueOnce(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT}) {
            INDArray x = Nd4j.createFromArray(POINTS).castTo(type);
            INDArray out = Nd4j.exec(new Log10(x))[0];
            assertEquals(type, out.dataType());
            INDArray expected = Nd4j.exec(new Log10(x.castTo(DataType.DOUBLE)))[0].castTo(type);
            for (int i = 0; i < POINTS.length; i++) {
                assertEquals(expected.getDouble(i), out.getDouble(i), 0.0,
                        type + " log10(" + x.getDouble(i) + ")");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gradientIsTheReciprocalOfXTimesLn10(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.createFromArray(0.5, 1.5, 2.0, 7.0, 13.25, 100.0).reshape(2, 3));
        SDVariable loss = sd.math().log10(x).sum("loss");
        loss.markAsLoss();
        String err = OpValidation.validate(new TestCase(sd).gradientCheck(true));
        assertNull(err, "log10 gradient check failed: " + err);
    }
}
