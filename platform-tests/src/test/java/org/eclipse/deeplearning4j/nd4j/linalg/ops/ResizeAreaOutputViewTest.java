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
import org.nd4j.linalg.api.ops.impl.image.ResizeArea;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * {@code resize_area}'s op impl (generic/images/resize_area.cpp) reshapes its own
 * {@code OUTPUT_VARIABLE(0)} to a canonical 4D shape with {@code reshape(order, shape, false)}
 * before calling {@code helpers::resizeAreaFunctor}, then deletes that reshaped wrapper; it never
 * copies back into the original output explicitly, so the resize only lands in the caller's
 * array if that reshape produced a true view (shares the output's own buffer) rather than a copy.
 * {@code ImageResizeParityTest}'s class comment records that the CUDA area kernel once assumed a
 * dense C-order output and sized its row cache by the output width, which breaks for any
 * non-dense output. That test's area section (areaMatchesTheReference, areaReadsImagesOfAnyLayout)
 * only ever resizes into a freshly allocated, dense output; it never calls the op with a caller
 * supplied, non-dense OUTPUT view, so a regression in the non-dense output path would not be
 * caught there. This class fills that gap: it resizes into (a) a dense, freshly allocated output
 * and (b) a non-dense view — offset in every dimension and additionally strided (every other
 * column) in the width dimension — carved out of a larger sentinel-filled parent array, and checks
 * both that the view holds the same result as the dense case and that every element of the parent
 * outside the view keeps its sentinel value untouched.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class ResizeAreaOutputViewTest extends BaseNd4jTestWithBackends {

    private static final float SENTINEL = -31337f;

    private static long size(long... shape) {
        long n = 1;
        for (long s : shape) n *= s;
        return n;
    }

    /** Multiples of 1/8 below 128: exact in FLOAT, and the op's output dtype is always FLOAT32. */
    private static INDArray data(Random random, long... shape) {
        double[] values = new double[(int) size(shape)];
        for (int i = 0; i < values.length; i++)
            values[i] = Math.floor(random.nextDouble() * 2000 - 1000) / 8;
        return Nd4j.createFromArray(values).reshape(shape).castTo(DataType.FLOAT);
    }

    private static double[] flat(INDArray a) {
        return a.dup('c').castTo(DataType.DOUBLE).data().asDouble();
    }

    private static float resizeScale(long in, long out) {
        return in / (float) out;
    }

    /** The weight of input column/row v in the output bucket [inStart, inEnd) of the area resize. */
    private static double edgeScale(long v, float inStart, float inEnd, float scale) {
        return v < inStart ? (v + 1 > inEnd ? scale : v + 1 - inStart) : (v + 1 > inEnd ? inEnd - v : 1.0);
    }

    private static int bound(long v, long limit) {
        return (int) Math.min(limit - 1, Math.max(0, v));
    }

    /** Independent TensorFlow-style area resize reference (align_corners=false), lifted from the
     *  same algorithm ImageResizeParityTest#areaReference computes, duplicated here because that
     *  method is private to its own class. */
    private static double[] areaReference(double[] in, int b, int h, int w, int c, int oh, int ow) {
        float hs = resizeScale(h, oh);
        float ws = resizeScale(w, ow);
        double scale = 1.0 / ((double) hs * (double) ws);
        double[] out = new double[b * oh * ow * c];
        for (int y = 0; y < oh; y++) {
            float inY = y * hs, inY1 = (y + 1) * hs;
            long yStart = (long) Math.floor(inY), yEnd = (long) Math.ceil(inY1);
            for (int x = 0; x < ow; x++) {
                float inX = x * ws, inX1 = (x + 1) * ws;
                long xStart = (long) Math.floor(inX), xEnd = (long) Math.ceil(inX1);
                double startScale = edgeScale(xStart, inX, inX1, ws);
                double endScale = edgeScale(xEnd - 1, inX, inX1, ws);
                for (int bb = 0; bb < b; bb++)
                    for (int ch = 0; ch < c; ch++) {
                        double total = 0;
                        for (long i = yStart; i < yEnd; i++) {
                            double scaleY = i < inY ? (i + 1 > inY1 ? hs : i + 1 - inY) : (i + 1 > inY1 ? inY1 - i : 1.0);
                            int row = bound(i, h);
                            double sumY = in[((bb * h + row) * w + bound(xStart, w)) * c + ch] * startScale;
                            if (xStart + 1 != xEnd) {
                                for (long xx = xStart + 1; xx < xEnd - 1; xx++)
                                    sumY += in[((bb * h + row) * w + bound(xx, w)) * c + ch];
                                sumY += in[((bb * h + row) * w + bound(xEnd - 1, w)) * c + ch] * endScale;
                            }
                            total += sumY * scaleY;
                        }
                        out[((bb * oh + y) * ow + x) * c + ch] = total * scale;
                    }
            }
        }
        return out;
    }

    private static void assertClose(double[] expected, double[] actual, double tolerance, String what) {
        assertEquals(expected.length, actual.length, what + ": number of elements");
        for (int i = 0; i < actual.length; i++)
            if (Math.abs(expected[i] - actual[i]) > tolerance * (1 + Math.abs(expected[i])))
                throw new AssertionError(what + ": element " + i + " is " + actual[i] + ", expected " + expected[i]);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void areaResizeIntoDenseAndNonDenseOutputsAgree(Nd4jBackend backend) {
        Random random = new Random(1337);
        final int b = 2, h = 4, w = 6, c = 3, oh = 2, ow = 3;
        INDArray images = data(random, b, h, w, c);
        double[] expected = areaReference(flat(images), b, h, w, c, oh, ow);

        // (a) dense, freshly allocated output (the executioner allocates it from the shape fn)
        INDArray dense = Nd4j.image().resizeArea(images, oh, ow, false);
        assertEquals(DataType.FLOAT, dense.dataType(), "resize_area output dtype");
        assertClose(expected, flat(dense), 1e-4, "dense output");

        // (b) a non-dense view: offset by 1 in every dimension, and strided by 2 along the width
        // (column) dimension, carved out of a larger sentinel-filled parent.
        long[] parentShape = {b + 1, oh + 1, 2 * ow + 1, c + 1};
        INDArray parent = Nd4j.valueArrayOf(parentShape, SENTINEL, DataType.FLOAT);
        INDArray view = parent.get(NDArrayIndex.interval(1, b + 1), NDArrayIndex.interval(1, oh + 1),
                NDArrayIndex.interval(1, 2, 2 * ow + 1), NDArrayIndex.interval(1, c + 1));
        Nd4j.exec(new ResizeArea(images, view, oh, ow, false));
        assertClose(expected, flat(view), 1e-4, "non-dense output view");

        // every element of the parent that the view's index pattern does not cover must still be
        // the untouched sentinel: the op must respect the view's real strides, not write past it
        // or assume a dense row/column layout.
        for (int bb = 0; bb < parentShape[0]; bb++) {
            for (int yy = 0; yy < parentShape[1]; yy++) {
                for (int xx = 0; xx < parentShape[2]; xx++) {
                    for (int ch = 0; ch < parentShape[3]; ch++) {
                        boolean inView = bb >= 1 && bb < b + 1 && yy >= 1 && yy < oh + 1
                                && xx >= 1 && xx < 2 * ow + 1 && (xx - 1) % 2 == 0 && ch >= 1 && ch < c + 1;
                        float actual = parent.getFloat(bb, yy, xx, ch);
                        if (!inView) {
                            assertEquals(SENTINEL, actual, "parent sentinel at " + bb + "," + yy + "," + xx + "," + ch);
                        } else {
                            int vb = bb - 1, vy = yy - 1, vx = (xx - 1) / 2, vc = ch - 1;
                            double expectedValue = expected[((vb * oh + vy) * ow + vx) * c + vc];
                            if (Math.abs(expectedValue - actual) > 1e-4 * (1 + Math.abs(expectedValue)))
                                throw new AssertionError("view element " + vb + "," + vy + "," + vx + "," + vc
                                        + " is " + actual + ", expected " + expectedValue);
                        }
                    }
                }
            }
        }
    }
}
