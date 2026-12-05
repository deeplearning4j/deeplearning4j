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
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Collections;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.nd4j.linalg.indexing.NDArrayIndex.all;
import static org.nd4j.linalg.indexing.NDArrayIndex.interval;

/**
 * concat_bp with a zero-width input along the concat axis -- the empty past-KV cache at the first decode step.
 * The empty input's gradient is the empty array, and every non-empty input's gradient is exactly its own slice
 * of the upstream gradient. The sub-array range encoding reads an equal (start, end) pair as the WHOLE axis, so
 * an unguarded [startPos, startPos) slice selected every row instead of none and the assign into the empty
 * gradient threw "Cannot assign to an empty array". Covers the empty input first (startPos == 0, the KV case)
 * and in the middle (startPos > 0), for every float dtype concat_bp outputs.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class ConcatBpEmptyInputTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FLOAT_TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

    // Upstream gradient comes from loss = sum(concat * w): d(loss)/d(concat) == w, so each input's gradient
    // must equal its own slice of w along the concat axis. Small integers are exact in HALF and BFLOAT16.
    private static INDArray weights(DataType type, long width) {
        return Nd4j.linspace(DataType.DOUBLE, 1, 2 * width, 1).reshape('c', 2, 1, width, 1).castTo(type);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void emptyFirstInputHasEmptyGradientAndOthersGetTheirSlice(Nd4jBackend backend) {
        for (DataType type : FLOAT_TYPES) {
            try (SameDiff sd = SameDiff.create()) {
                // The empty past arrives as a placeholder, exactly like an empty past-KV cache (variables
                // cannot hold empty arrays). concat_bp still produces every input's gradient, the empty one
                // included, so the zero-width chunk is exercised even though only "cur" is requested.
                SDVariable past = sd.placeHolder("past", type, 2, 1, -1, 1);
                SDVariable cur = sd.var("cur", Nd4j.ones(type, 2, 1, 1, 1));
                INDArray w = weights(type, 1);
                SDVariable cat = sd.concat("cat", 2, past, cur);
                SDVariable loss = cat.mul(sd.constant("w", w)).sum("loss");
                sd.setLossVariables(loss);

                Map<String, INDArray> grads = sd.calculateGradients(
                        Collections.singletonMap("past", Nd4j.create(type, 2, 1, 0, 1)), "cur");
                assertEquals(w, grads.get("cur"), type + ": the non-empty input's gradient is its slice of the upstream gradient");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void emptyMiddleInputHasEmptyGradientAndOthersGetTheirSlice(Nd4jBackend backend) {
        for (DataType type : FLOAT_TYPES) {
            try (SameDiff sd = SameDiff.create()) {
                SDVariable a = sd.var("a", Nd4j.ones(type, 2, 1, 2, 1));
                SDVariable empty = sd.placeHolder("empty", type, 2, 1, -1, 1);
                SDVariable b = sd.var("b", Nd4j.ones(type, 2, 1, 1, 1));
                INDArray w = weights(type, 3);
                SDVariable cat = sd.concat("cat", 2, a, empty, b);
                SDVariable loss = cat.mul(sd.constant("w", w)).sum("loss");
                sd.setLossVariables(loss);

                Map<String, INDArray> grads = sd.calculateGradients(
                        Collections.singletonMap("empty", Nd4j.create(type, 2, 1, 0, 1)), "a", "b");
                assertEquals(w.get(all(), all(), interval(0, 2), all()).dup(), grads.get("a"),
                        type + ": the input before the empty one gets rows [0, 2)");
                assertEquals(w.get(all(), all(), interval(2, 3), all()).dup(), grads.get("b"),
                        type + ": the input after the empty one gets row [2, 3)");
            }
        }
    }
}
