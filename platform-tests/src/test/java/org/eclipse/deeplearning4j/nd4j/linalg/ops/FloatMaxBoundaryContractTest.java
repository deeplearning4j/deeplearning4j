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
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.custom.LogSumExp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TopK;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentMin;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentProd;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentMax;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentMin;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Ops whose semantics hinge on the float range boundary (+-FLT_MAX vs +-inf) must agree on every
 * backend: identities are the TRUE identities (+-inf), "lowest/highest finite" fills are exactly
 * +-Float.MAX_VALUE, and a value AT the boundary is an ordinary, selectable value.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class FloatMaxBoundaryContractTest extends BaseNd4jTestWithBackends {

    private static final float NEG_INF = Float.NEGATIVE_INFINITY;
    private static final float POS_INF = Float.POSITIVE_INFINITY;
    private static final float LOWEST = -Float.MAX_VALUE;

    private static float[] run(org.nd4j.linalg.api.ops.CustomOp op) {
        INDArray[] out = Nd4j.exec(op);
        return out[0].toFloatVector();
    }

    private static float[] runFlat(org.nd4j.linalg.api.ops.CustomOp op) {
        INDArray[] out = Nd4j.exec(op);
        return out[0].reshape(out[0].length()).toFloatVector();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSortedSegmentSingleElementFirstSegment(Nd4jBackend backend) {
        // The CPU 1D loop started at e = 1 and wrote only inside the loop, so a single-element
        // first segment kept the nullified 0 (prod: 1).
        INDArray ids = Nd4j.createFromArray(0, 1, 1);
        assertArrayEquals(new float[]{5f, 2f},
                run(new SegmentMax(Nd4j.createFromArray(5f, 1f, 2f), ids)), 0f, "segment_max");
        assertArrayEquals(new float[]{-5f, 1f},
                run(new SegmentMin(Nd4j.createFromArray(-5f, 1f, 2f), ids)), 0f, "segment_min");
        assertArrayEquals(new float[]{3f, 8f},
                run(new SegmentProd(Nd4j.createFromArray(3f, 2f, 4f), ids)), 0f, "segment_prod");
        assertArrayEquals(new float[]{7f},
                run(new SegmentMax(Nd4j.createFromArray(new float[]{7f}), Nd4j.createFromArray(new int[]{0}))),
                0f, "segment_max, single element");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSortedSegmentMaxEmptySegmentIsZeroAndInfinitySegmentKeepsInfinity(Nd4jBackend backend) {
        // TF semantics: an empty sorted segment holds 0. A non-empty segment of -inf is -inf (the
        // identity is -inf, not -FLT_MAX).
        INDArray x = Nd4j.createFromArray(new float[][]{{NEG_INF, NEG_INF}, {3f, 4f}});
        INDArray ids = Nd4j.createFromArray(0, 2);
        assertArrayEquals(new float[]{NEG_INF, NEG_INF, 0f, 0f, 3f, 4f},
                runFlat(new SegmentMax(x, ids)), 0f, "segment_max 2D");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testUnsortedSegmentEmptyFillIsFiniteBoundary(Nd4jBackend backend) {
        // unsorted_segment_max: empty -> -FLT_MAX (lowest finite), a -inf segment stays -inf.
        INDArray x2 = Nd4j.createFromArray(new float[][]{{NEG_INF, NEG_INF}, {1f, 2f}});
        INDArray ids = Nd4j.createFromArray(0, 1);
        assertArrayEquals(new float[]{NEG_INF, NEG_INF, 1f, 2f, LOWEST, LOWEST},
                runFlat(new UnsortedSegmentMax(x2, ids, 3)), 0f, "unsorted_segment_max 2D");

        INDArray x2min = Nd4j.createFromArray(new float[][]{{POS_INF, POS_INF}, {1f, 2f}});
        assertArrayEquals(new float[]{POS_INF, POS_INF, 1f, 2f, Float.MAX_VALUE, Float.MAX_VALUE},
                runFlat(new UnsortedSegmentMin(x2min, ids, 3)), 0f, "unsorted_segment_min 2D");

        INDArray x1 = Nd4j.createFromArray(NEG_INF, 1f);
        assertArrayEquals(new float[]{NEG_INF, 1f, LOWEST},
                run(new UnsortedSegmentMax(x1, ids, 3)), 0f, "unsorted_segment_max 1D");
        INDArray x1min = Nd4j.createFromArray(POS_INF, 1f);
        assertArrayEquals(new float[]{POS_INF, 1f, Float.MAX_VALUE},
                run(new UnsortedSegmentMin(x1min, ids, 3)), 0f, "unsorted_segment_min 1D");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLogSumExpNonFiniteMax(Nd4jBackend backend) {
        // TF semantics: an infinite max is not used as the shift (inf - inf = NaN).
        INDArray x = Nd4j.createFromArray(new float[][]{
                {NEG_INF, NEG_INF, NEG_INF},
                {1f, 2f, 3f},
                {POS_INF, 0f, 1f},
                {LOWEST, LOWEST, LOWEST}});
        float[] lse = run(new LogSumExp(x, 1));
        double expected = Math.log(Math.exp(1) + Math.exp(2) + Math.exp(3));
        assertEquals(NEG_INF, lse[0], 0f, "all -inf row");
        assertEquals(expected, lse[1], 1e-5, "finite row");
        assertEquals(POS_INF, lse[2], 0f, "row holding +inf");
        assertEquals(LOWEST + (float) Math.log(3), lse[3], Math.ulp(Float.MAX_VALUE), "all -FLT_MAX row");

        float[] full = run(new LogSumExp(Nd4j.createFromArray(NEG_INF, NEG_INF)));
        assertEquals(NEG_INF, full[0], 0f, "full reduction of all -inf");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKSelectsBoundaryAndInfiniteValues(Nd4jBackend backend) {
        // CUDA top_k used +-max sentinels, so -FLT_MAX / -inf elements were never selectable.
        INDArray[] out = Nd4j.exec(new TopK(Nd4j.createFromArray(new float[][]{{NEG_INF, LOWEST, NEG_INF}}), 1, true));
        assertEquals(LOWEST, out[0].getFloat(0), 0f, "top-1 value");
        assertEquals(1L, out[1].getLong(0), "top-1 index");

        INDArray[] allInf = Nd4j.exec(new TopK(Nd4j.createFromArray(new float[][]{{NEG_INF, NEG_INF}}), 1, true));
        assertEquals(NEG_INF, allInf[0].getFloat(0), 0f, "top-1 of an all -inf row");
    }
}
