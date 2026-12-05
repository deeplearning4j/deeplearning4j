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

package org.eclipse.deeplearning4j.nd4j.linalg.api.ndarray;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@link INDArray#equalsWithEps} matches elements that are equal or within eps. Two same-signed
 * infinities are equal although their difference is NaN, so a masked logit row (-inf columns)
 * equals itself; NaN still equals nothing, as in the exact (eps 0) comparison.
 */
public class EqualsWithEpsInfinityTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sameSignedInfinitiesAreEqual(Nd4jBackend backend) {
        for (DataType type : FLOATS) {
            INDArray masked = Nd4j.createFromArray(Double.NEGATIVE_INFINITY, 0.25, Double.POSITIVE_INFINITY,
                    Double.NEGATIVE_INFINITY).reshape(2, 2).castTo(type);
            INDArray copy = masked.dup();
            for (double eps : new double[]{0.0, 1e-5, 0.5}) {
                assertTrue(masked.equalsWithEps(copy, eps), type + " infinities at the same places, eps " + eps);
            }
            assertTrue(masked.equals(copy), type + " equals() of an array holding infinities");

            INDArray flipped = masked.dup();
            flipped.putScalar(new long[]{1, 0}, Double.NEGATIVE_INFINITY);
            assertFalse(masked.equalsWithEps(flipped, 0.5), type + " +inf against -inf");
            INDArray finite = masked.dup();
            finite.putScalar(new long[]{0, 0}, -60000.0);
            assertFalse(masked.equalsWithEps(finite, 0.5), type + " -inf against a finite value");
            INDArray near = masked.dup();
            near.putScalar(new long[]{0, 1}, 0.375);
            assertTrue(masked.equalsWithEps(near, 0.5), type + " a finite difference within eps");
            assertFalse(masked.equalsWithEps(near, 1e-5), type + " a finite difference past eps");

            INDArray withNaN = masked.dup();
            withNaN.putScalar(new long[]{0, 1}, Double.NaN);
            assertFalse(withNaN.equalsWithEps(withNaN.dup(), 0.5), type + " NaN equals nothing");

            INDArray scalar = Nd4j.scalar(Double.NEGATIVE_INFINITY).castTo(type);
            assertTrue(scalar.equalsWithEps(scalar.dup(), 1e-5), type + " an infinite scalar equals itself");
            assertFalse(scalar.equalsWithEps(Nd4j.scalar(Double.POSITIVE_INFINITY).castTo(type), 1e-5),
                    type + " -inf scalar against +inf");
        }
    }
}
