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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

/**
 * {@link NmsReference}, {@link NonMaxSuppressionTest} and {@link NonMaxSuppressionRuntimeCountTest}
 * already cover ties, score thresholds, IoU thresholds and the output-size cap extensively, each
 * largely in isolation. This class adds one small, deliberately engineered case that puts a
 * three-way score tie, a score threshold exclusion, an IoU similarity landing exactly on the IoU
 * threshold, and an output-size cap that cuts the candidate list short all in the same six boxes,
 * for all three variants (V2, V3, OVERLAPS) together — the combination most likely to expose an
 * interaction bug between the tie-break, the suppression boundary and the cutoff that a test
 * exercising each in isolation would miss.
 *
 * <p>Boxes 0 and 1 are congruent 12x12 squares shifted by 4 along y, which gives
 * IoU(0, 1) = (12 - 4) / (12 + 4) = 0.5 exactly, equal to the IoU threshold used here. Per the
 * shared contract ({@code image_suppression.h}), V2 suppresses only when similarity &gt;
 * threshold, so an exact tie does NOT suppress and box 1 survives; V3 and OVERLAPS suppress when
 * similarity &gt;= threshold, so box 1 is dropped there. That changes which box fills the third
 * (capped) output slot, so V2 and V3/OVERLAPS deliberately select different index sets from the
 * same input — both are asserted explicitly below, not just checked against each other.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class NonMaxSuppressionCombinedTieThresholdLimitTest extends BaseNd4jTestWithBackends {

    // boxes 0 and 1 overlap at exactly IoU 0.5; box 2 is a third 0.9-score box, far from both;
    // box 3 is an isolated, lower-score box; box 4 exactly duplicates box 0 (IoU 1.0, always
    // suppressed once box 0 is kept); box 5's score is below the score threshold.
    private static final double[][] BOXES = {
            {0, 0, 12, 12},
            {4, 0, 16, 12},
            {0, 20, 12, 32},
            {100, 100, 112, 112},
            {0, 0, 12, 12},
            {200, 200, 212, 212},
    };
    private static final double[] SCORES = {0.9, 0.9, 0.9, 0.5, 0.3, 0.1};
    private static final int MAX_OUTPUT = 3;
    private static final double IOU_THRESHOLD = 0.5;
    private static final double SCORE_THRESHOLD = 0.2;

    // V2: visiting 0,1,2,3,4 in that tie-broken order, box 1 survives the exact-0.5 tie against
    // box 0, so boxes {0,1,2} already fill the cap before box 3 is ever considered.
    private static final int[] EXPECTED_V2 = {0, 1, 2};
    // V3 / OVERLAPS: box 1 is suppressed by the exact-0.5 tie against box 0, so box 3 fills the
    // slot box 1 would otherwise have taken.
    private static final int[] EXPECTED_V3_OR_OVERLAPS = {0, 2, 3};

    private static INDArray run(NmsReference.Variant variant, double[][] data, DataType dtype) {
        DynamicCustomOp op = variant.newOp();
        op.addInputArgument(NmsReference.matrix(data, data[0].length, dtype), NmsReference.vector(SCORES, dtype));
        op.addIArgument(MAX_OUTPUT);
        op.addTArgument(IOU_THRESHOLD, SCORE_THRESHOLD);
        return Nd4j.exec(op)[0];
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void v2KeepsTheExactTieAndV3OverlapsDropIt(Nd4jBackend backend) {
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            int[] referenceV2 = NmsReference.select(NmsReference.Variant.V2, BOXES, SCORES, MAX_OUTPUT,
                    IOU_THRESHOLD, SCORE_THRESHOLD);
            int[] referenceV3 = NmsReference.select(NmsReference.Variant.V3, BOXES, SCORES, MAX_OUTPUT,
                    IOU_THRESHOLD, SCORE_THRESHOLD);
            double[][] overlaps = NmsReference.iouMatrix(BOXES);
            int[] referenceOverlaps = NmsReference.select(NmsReference.Variant.OVERLAPS, overlaps, SCORES, MAX_OUTPUT,
                    IOU_THRESHOLD, SCORE_THRESHOLD);

            assertArrayEquals(EXPECTED_V2, referenceV2, dtype + ": hand-derived V2 selection");
            assertArrayEquals(EXPECTED_V3_OR_OVERLAPS, referenceV3, dtype + ": hand-derived V3 selection");
            assertArrayEquals(EXPECTED_V3_OR_OVERLAPS, referenceOverlaps, dtype + ": hand-derived OVERLAPS selection");

            NmsReference.assertSelection(referenceV2, run(NmsReference.Variant.V2, BOXES, dtype), dtype + " V2");
            NmsReference.assertSelection(referenceV3, run(NmsReference.Variant.V3, BOXES, dtype), dtype + " V3");
            NmsReference.assertSelection(referenceOverlaps, run(NmsReference.Variant.OVERLAPS, overlaps, dtype),
                    dtype + " OVERLAPS");
        }
    }
}
