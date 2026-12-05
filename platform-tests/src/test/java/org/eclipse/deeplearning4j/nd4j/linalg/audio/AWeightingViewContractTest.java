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

package org.eclipse.deeplearning4j.nd4j.linalg.audio;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.audio.AWeighting;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * a_weighting (helpers/{cpu,cuda}/audio.*) is elementwise over the frequencies' logical order: a strided
 * column view and a transposed view must produce the IEC 61672 curve at each logical element. The helpers
 * once indexed both buffers linearly, so any non-dense frequencies read the wrong elements.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class AWeightingViewContractTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testViewsFollowLogicalOrder(Nd4jBackend backend) {
        INDArray base = Nd4j.linspace(20.0, 20000.0, 48, DataType.DOUBLE).reshape('c', 6, 8);
        INDArray[] views = {
                base.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 8)),  // stride-2 columns
                base.transpose(),                                               // F-ordered view
                base,                                                           // dense control
        };
        String[] names = {"strided columns", "transpose", "dense"};
        for (int v = 0; v < views.length; v++) {
            INDArray in = views[v];
            INDArray actual = Nd4j.exec(new AWeighting(in))[0];
            INDArray expected = reference(in);
            assertArrayEquals(expected.shape(), actual.shape(), names[v] + ": shape");
            assertTrue(expected.equalsWithEps(actual, 1e-9),
                    names[v] + ": values differ\nexpected=" + expected + "\nactual=" + actual);
        }
    }

    private static INDArray reference(INDArray in) {
        INDArray dense = in.dup('c');
        INDArray out = Nd4j.create(DataType.DOUBLE, dense.shape());
        for (long i = 0; i < dense.length(); i++) {
            double f = dense.getDouble(i);
            double f2 = f * f;
            double num = 12194.0 * 12194.0 * f2 * f2;
            double den = (f2 + 20.6 * 20.6) * Math.sqrt((f2 + 107.7 * 107.7) * (f2 + 737.9 * 737.9))
                    * (f2 + 12194.0 * 12194.0);
            double ra = den > 1e-30 ? num / den : 0.0;
            out.putScalar(i, ra > 1e-30 ? 20.0 * Math.log10(ra) + 2.0 : -100.0);
        }
        return out;
    }
}
