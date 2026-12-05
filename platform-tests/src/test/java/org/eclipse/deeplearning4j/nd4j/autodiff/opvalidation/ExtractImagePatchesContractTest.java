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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.image.ExtractImagePatches;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Pins extract_image_patches (extract_patches.cpp / .cu) to TF's tf.image.extract_patches semantics:
 * out[b, i, j, (kh * kW + kw) * C + c] = in[b, i*sH - padTop + kh*rH, j*sW - padLeft + kw*rW, c], zero
 * outside the image, where SAME's leading pad is max(0, (out - 1) * s + kEff - in) / 2 and VALID's is 0.
 *
 * The helper once hardcoded SAME's leading pad as 1 whenever k * rate >= 3, which is TF's value only for
 * stride 1 with kEff <= 4; the cases below include stride 2 over an even extent (pad 0), k = 5 (pad 2) and
 * a dilated window. Batch 2 also covers the helper's per-batch thread split.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class ExtractImagePatchesContractTest extends BaseNd4jTestWithBackends {

    // {inH, inW, kH, kW, sH, sW, rH, rW, same}
    private static final int[][] CASES = {
            {3, 3, 2, 2, 1, 1, 1, 1, 1},   // TestMiscOpValidation#testExtractImagePatches's TF case
            {8, 8, 3, 3, 2, 2, 1, 1, 1},   // stride 2, even extent: leading pad 0
            {7, 7, 5, 5, 1, 1, 1, 1, 1},   // k = 5: leading pad 2
            {9, 6, 3, 3, 2, 2, 2, 2, 1},   // dilated: kEff 5, leading pads {2, 1}
            {8, 7, 3, 2, 2, 1, 1, 1, 0},   // VALID
    };

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatchesTfSemantics(Nd4jBackend backend) {
        for (int[] c : CASES) {
            INDArray in = Nd4j.rand(DataType.DOUBLE, 2, c[0], c[1], 3);
            INDArray expected = reference(in, c[2], c[3], c[4], c[5], c[6], c[7], c[8] != 0);
            INDArray actual = Nd4j.exec(new ExtractImagePatches(in, c[2], c[3], c[4], c[5], c[6], c[7], c[8] != 0))[0];
            String what = "extract_image_patches " + Arrays.toString(c);
            assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
            assertTrue(expected.equalsWithEps(actual, 1e-12),
                    what + ": values differ\nexpected=" + expected + "\nactual=" + actual);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testWindowsStridesAndRatesBelowOneAreRejected(Nd4jBackend backend) {
        // The output extents divide by the strides (a zero stride was an integer division by zero) and the window
        // walk steps by the rates, so a window, stride or rate below 1 may never reach the helpers.
        INDArray in = Nd4j.rand(DataType.DOUBLE, 2, 6, 6, 3);
        // {kH, kW, sH, sW, rH, rW}
        int[][] bad = {
                {0, 2, 1, 1, 1, 1}, {2, 0, 1, 1, 1, 1}, {-1, 2, 1, 1, 1, 1},
                {2, 2, 0, 1, 1, 1}, {2, 2, 1, 0, 1, 1}, {2, 2, -1, 1, 1, 1},
                {2, 2, 1, 1, 0, 1}, {2, 2, 1, 1, 1, 0}, {2, 2, 1, 1, -2, 1}};
        for (boolean same : new boolean[]{true, false}) {
            for (int[] c : bad) {
                assertThrows(RuntimeException.class,
                        () -> Nd4j.exec(new ExtractImagePatches(in, c[0], c[1], c[2], c[3], c[4], c[5], same)),
                        "extract_image_patches " + Arrays.toString(c) + " same=" + same);
            }
        }
        // A VALID window larger than the image leaves no patch: a negative output extent.
        INDArray small = Nd4j.rand(DataType.DOUBLE, 2, 3, 3, 3);
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(new ExtractImagePatches(small, 5, 5, 1, 1, 1, 1, false)));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBooleanAndIntegerImagesAreMovedUnchanged(Nd4jBackend backend) {
        // Pure data movement: the op admits every type and the CUDA helper dispatched SD_COMMON_TYPES, but the CPU
        // helper stopped at the numeric types, so a BOOL image ran on one backend and not the other.
        int[][] cases = {{5, 4, 2, 2, 1, 1, 1, 1, 1}, {5, 4, 3, 2, 2, 1, 1, 1, 0}};
        DataType[] types = {DataType.BOOL, DataType.INT8, DataType.UINT8, DataType.INT16, DataType.INT32,
                DataType.INT64, DataType.HALF, DataType.FLOAT};
        for (DataType type : types) {
            for (int[] c : cases) {
                INDArray random = Nd4j.rand(DataType.DOUBLE, 2, c[0], c[1], 3);
                INDArray in = type == DataType.BOOL ? random.gt(0.5) : random.muli(100).castTo(type);
                INDArray expected = reference(in.castTo(DataType.DOUBLE), c[2], c[3], c[4], c[5], c[6], c[7], c[8] != 0);
                INDArray actual = Nd4j.exec(new ExtractImagePatches(in, c[2], c[3], c[4], c[5], c[6], c[7], c[8] != 0))[0];
                String what = "extract_image_patches " + type + " " + Arrays.toString(c);
                assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
                assertTrue(expected.equalsWithEps(actual.castTo(DataType.DOUBLE), 0.0),
                        what + ": values differ\nexpected=" + expected + "\nactual=" + actual);
            }
        }
    }

    private static INDArray reference(INDArray in, int kH, int kW, int sH, int sW, int rH, int rW, boolean same) {
        long b = in.size(0), iH = in.size(1), iW = in.size(2), ch = in.size(3);
        long kEffH = kH + (long) (kH - 1) * (rH - 1);
        long kEffW = kW + (long) (kW - 1) * (rW - 1);
        long oH = same ? (iH + sH - 1) / sH : (iH - kEffH + sH) / sH;
        long oW = same ? (iW + sW - 1) / sW : (iW - kEffW + sW) / sW;
        long padTop = same ? Math.max(0, (oH - 1) * sH + kEffH - iH) / 2 : 0;
        long padLeft = same ? Math.max(0, (oW - 1) * sW + kEffW - iW) / 2 : 0;
        INDArray out = Nd4j.zeros(DataType.DOUBLE, b, oH, oW, (long) kH * kW * ch);
        for (long n = 0; n < b; n++)
            for (long i = 0; i < oH; i++)
                for (long j = 0; j < oW; j++)
                    for (long kh = 0; kh < kH; kh++)
                        for (long kw = 0; kw < kW; kw++) {
                            long row = i * sH - padTop + kh * rH;
                            long col = j * sW - padLeft + kw * rW;
                            if (row < 0 || col < 0 || row >= iH || col >= iW) continue;
                            for (long c = 0; c < ch; c++)
                                out.putScalar(new long[]{n, i, j, (kh * kW + kw) * ch + c}, in.getDouble(n, row, col, c));
                        }
        return out;
    }
}
