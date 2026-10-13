/*
 *  ******************************************************************************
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

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.image.NonMaxSuppression;
import org.nd4j.linalg.api.ops.impl.image.NonMaxSuppressionV3;
import org.nd4j.linalg.api.ops.impl.image.NonMaxSuppressionWithOverlaps;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Host reference for the three non_max_suppression ops, plus generators whose cases
 * stay away from every decision boundary in the dtype under test.
 *
 * Selection contract shared by every backend:
 * <ul>
 *   <li>NaN scores are never candidates. non_max_suppression keeps score &gt;= scoreThreshold;
 *       the v3 and overlaps forms keep score &gt; scoreThreshold.</li>
 *   <li>Candidates are visited by descending score; equal scores (including -0.0 and 0.0)
 *       visit the lower index first.</li>
 *   <li>A candidate is compared only with already selected boxes. non_max_suppression
 *       suppresses when similarity &gt; iouThreshold; the v3 and overlaps forms when
 *       similarity &gt;= iouThreshold.</li>
 *   <li>Box similarity is IoU after normalizing each box's corners with min/max. A box with
 *       area &lt;= 0 has IoU 0 with every box. The overlaps form reads
 *       overlaps[candidate][selected].</li>
 *   <li>At most maxOut indices are selected.</li>
 * </ul>
 */
public final class NmsReference {

    public enum Variant {
        V2("non_max_suppression"),
        V3("non_max_suppression_v3"),
        OVERLAPS("non_max_suppression_overlaps");

        public final String opName;

        Variant(String opName) {
            this.opName = opName;
        }

        public DynamicCustomOp newOp() {
            switch (this) {
                case V2:
                    return new NonMaxSuppression();
                case V3:
                    return new NonMaxSuppressionV3();
                default:
                    return new NonMaxSuppressionWithOverlaps();
            }
        }
    }

    private NmsReference() {
    }

    /** Indices selected by {@code variant}; {@code data} is N x 4 boxes or the N x N overlaps matrix. */
    public static int[] select(Variant variant, double[][] data, double[] scores, int maxOut,
                               double iouThreshold, double scoreThreshold) {
        List<Integer> candidates = new ArrayList<>();
        for (int i = 0; i < scores.length; i++) {
            double s = scores[i];
            if (Double.isNaN(s)) {
                continue;
            }
            if (variant == Variant.V2 ? s >= scoreThreshold : s > scoreThreshold) {
                candidates.add(i);
            }
        }
        candidates.sort((a, b) -> {
            double sa = scores[a], sb = scores[b];
            if (sa == sb) {
                return Integer.compare(a, b);
            }
            return sa > sb ? -1 : 1;
        });

        List<Integer> selected = new ArrayList<>();
        for (int candidate : candidates) {
            if (selected.size() >= maxOut) {
                break;
            }
            boolean keep = true;
            for (int chosen : selected) {
                double similarity = variant == Variant.OVERLAPS
                        ? data[candidate][chosen]
                        : iou(data[candidate], data[chosen]);
                boolean suppress = variant == Variant.V2
                        ? similarity > iouThreshold
                        : similarity >= iouThreshold;
                if (suppress) {
                    keep = false;
                    break;
                }
            }
            if (keep) {
                selected.add(candidate);
            }
        }
        int[] out = new int[selected.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = selected.get(i);
        }
        return out;
    }

    /** IoU with the native operation order; boxes are [y1, x1, y2, x2] in any corner order. */
    public static double iou(double[] a, double[] b) {
        double yMinA = Math.min(a[0], a[2]), xMinA = Math.min(a[1], a[3]);
        double yMaxA = Math.max(a[0], a[2]), xMaxA = Math.max(a[1], a[3]);
        double yMinB = Math.min(b[0], b[2]), xMinB = Math.min(b[1], b[3]);
        double yMaxB = Math.max(b[0], b[2]), xMaxB = Math.max(b[1], b[3]);
        double areaA = (yMaxA - yMinA) * (xMaxA - xMinA);
        double areaB = (yMaxB - yMinB) * (xMaxB - xMinB);
        if (areaA <= 0 || areaB <= 0) {
            return 0;
        }
        double interY = Math.min(yMaxA, yMaxB) - Math.max(yMinA, yMinB);
        double interX = Math.min(xMaxA, xMaxB) - Math.max(xMinA, xMinB);
        double inter = Math.max(interY, 0) * Math.max(interX, 0);
        return inter / (areaA + areaB - inter);
    }

    /** The N x N IoU matrix of {@code boxes}, the overlaps-form equivalent of a box case. */
    public static double[][] iouMatrix(double[][] boxes) {
        double[][] m = new double[boxes.length][boxes.length];
        for (int i = 0; i < boxes.length; i++) {
            for (int j = 0; j < boxes.length; j++) {
                m[i][j] = iou(boxes[i], boxes[j]);
            }
        }
        return m;
    }

    /**
     * Random boxes on a 1/16 grid, so every coordinate is exact in HALF and BFLOAT16 as well
     * as FLOAT and DOUBLE. Roughly a third of the boxes have swapped corners. A box is redrawn
     * while its IoU with an earlier box lies within {@code margin} of {@code iouThreshold},
     * so the rounding of the IoU arithmetic in the dtype under test cannot flip a decision.
     */
    public static double[][] randomBoxes(Random rng, int n, int fieldSize, double iouThreshold, double margin) {
        double[][] boxes = new double[n][];
        for (int i = 0; i < n; i++) {
            double[] box = null;
            for (int attempt = 0; box == null; attempt++) {
                if (attempt > 10_000) {
                    throw new IllegalStateException("Could not place box " + i + " outside the threshold margin");
                }
                double y = rng.nextInt(fieldSize * 16) / 16.0;
                double x = rng.nextInt(fieldSize * 16) / 16.0;
                double h = (8 + rng.nextInt(41)) / 16.0;
                double w = (8 + rng.nextInt(41)) / 16.0;
                double[] candidate = rng.nextInt(3) == 0
                        ? new double[]{y + h, x + w, y, x}
                        : new double[]{y, x, y + h, x + w};
                boolean clear = true;
                for (int j = 0; j < i && clear; j++) {
                    clear = Math.abs(iou(candidate, boxes[j]) - iouThreshold) >= margin;
                }
                if (clear) {
                    box = candidate;
                }
            }
            boxes[i] = box;
        }
        return boxes;
    }

    /**
     * Random asymmetric overlaps matrix with values k/256 (exact in every float dtype) and a
     * unit diagonal. No value equals {@code iouThreshold}.
     */
    public static double[][] randomOverlaps(Random rng, int n, double iouThreshold) {
        double[][] m = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double v;
                do {
                    v = rng.nextInt(257) / 256.0;
                } while (v == iouThreshold);
                m[i][j] = i == j ? 1.0 : v;
            }
        }
        return m;
    }

    /** n distinct scores k/denominator with 1 <= k < denominator, in random order. */
    public static double[] distinctScores(Random rng, int n, int denominator) {
        if (n >= denominator) {
            throw new IllegalArgumentException("Need n < denominator for distinct scores");
        }
        List<Integer> ks = new ArrayList<>();
        for (int k = 1; k < denominator; k++) {
            ks.add(k);
        }
        Collections.shuffle(ks, rng);
        double[] scores = new double[n];
        for (int i = 0; i < n; i++) {
            scores[i] = ks.get(i) / (double) denominator;
        }
        return scores;
    }

    /** Scores drawn from only {@code levels} values k/levels, so most scores tie. */
    public static double[] tiedScores(Random rng, int n, int levels) {
        double[] scores = new double[n];
        for (int i = 0; i < n; i++) {
            scores[i] = (1 + rng.nextInt(levels - 1)) / (double) levels;
        }
        return scores;
    }

    /** An N x cols matrix of {@code dtype}; N may be 0. */
    public static INDArray matrix(double[][] rows, int cols, DataType dtype) {
        if (rows.length == 0) {
            return Nd4j.create(dtype, 0, cols);
        }
        return Nd4j.createFromArray(rows).castTo(dtype);
    }

    /** A vector of {@code dtype}; may be empty. */
    public static INDArray vector(double[] values, DataType dtype) {
        if (values.length == 0) {
            return Nd4j.create(dtype, 0);
        }
        return Nd4j.createFromArray(values).castTo(dtype);
    }

    /** n unit boxes on a diagonal, no two overlapping. */
    public static double[][] separatedBoxes(int n) {
        double[][] boxes = new double[n][];
        for (int i = 0; i < n; i++) {
            boxes[i] = new double[]{2 * i, 2 * i, 2 * i + 1, 2 * i + 1};
        }
        return boxes;
    }

    /** {@code out} is the INT32 vector {@code expected}, narrowed to exactly its length. */
    public static void assertSelection(int[] expected, INDArray out, String label) {
        assertEquals(DataType.INT, out.dataType(), label + ": selected indices are INT32");
        assertArrayEquals(new long[]{expected.length}, out.shape(),
                label + ": output must be narrowed to the selected count; expected " + Arrays.toString(expected));
        assertEquals(expected.length == 0, out.isEmpty(), label + ": emptiness");
        if (expected.length > 0) {
            assertTrue(out.data().length() >= expected.length, label + ": buffer smaller than the shape");
            assertArrayEquals(expected, out.toIntVector(), label + ": selected indices");
        }
    }
}
