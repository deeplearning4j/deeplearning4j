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
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Pins vlm_cross_attention (vlm_ops.cpp) to projection-free multi-head scaled dot-product attention:
 * dim splits into numHeads heads of dim / numHeads, per head softmax(Q K^T * scale [+ causal mask]) V,
 * heads concatenated to [batch, seq_len, value_dim]; default scale 1 / sqrt(dim / numHeads); the causal
 * mask hides key j > query i in every batch and head.
 *
 * The op once transposed every key axis ([B, kv, D] -> [D, kv, B]), masked only batch 0 and ran an
 * un-max-subtracted softmax. Batch 2, value_dim != dim and score magnitudes past exp's double range pin
 * each of those.
 *
 * The same file's vlm_image_embed, vlm_patch_embed and vlm_2d_position_encode read and write their arrays by
 * logical position: vlm_image_embed reshaped in its input's order although its shape function allocates a C-ordered
 * output (an F-ordered image came out scrambled), and vlm_patch_embed / vlm_2d_position_encode indexed their arrays as
 * dense row-major buffers, vlm_patch_embed through the input's element type for an output of any float type.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class VlmCrossAttentionContractTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMultiHeadAttentionContract(Nd4jBackend backend) {
        int batch = 2, seqLen = 3, kvLen = 5, dim = 8, valueDim = 4, heads = 2;
        for (boolean causal : new boolean[]{false, true}) {
            for (double magnitude : new double[]{1.0, 20.0}) {
                INDArray q = Nd4j.randn(DataType.DOUBLE, batch, seqLen, dim).muli(magnitude);
                INDArray k = Nd4j.randn(DataType.DOUBLE, batch, kvLen, dim).muli(magnitude);
                INDArray v = Nd4j.randn(DataType.DOUBLE, batch, kvLen, valueDim);
                INDArray expected = reference(q, k, v, heads, causal);

                DynamicCustomOp op = DynamicCustomOp.builder("vlm_cross_attention")
                        .addInputs(q, k, v)
                        .addIntegerArguments(heads, causal ? 1 : 0)
                        .build();
                INDArray actual = Nd4j.exec(op)[0];

                String what = "vlm_cross_attention causal=" + causal + " magnitude=" + magnitude;
                assertArrayEquals(new long[]{batch, seqLen, valueDim}, actual.shape(), what + ": shape");
                // Scores reach ~1e3 at magnitude 20; BLAS vs. sequential dot order moves them by ~1e-13
                // relative, which exp carries into ~1e-10 on the probabilities.
                assertTrue(expected.equalsWithEps(actual, 1e-8),
                        what + ": values differ\nexpected=" + expected + "\nactual=" + actual);
            }
        }
    }

    private static INDArray reference(INDArray q, INDArray k, INDArray v, int heads, boolean causal) {
        long b = q.size(0), s = q.size(1), d = q.size(2), kv = k.size(1), dv = v.size(2);
        long dh = d / heads, dvh = dv / heads;
        double scale = 1.0 / Math.sqrt((double) dh);
        INDArray out = Nd4j.zeros(DataType.DOUBLE, b, s, dv);
        double[] scores = new double[(int) kv];
        for (long n = 0; n < b; n++)
            for (long h = 0; h < heads; h++)
                for (long i = 0; i < s; i++) {
                    double max = Double.NEGATIVE_INFINITY;
                    for (long j = 0; j < kv; j++) {
                        double dot = 0.0;
                        for (long e = 0; e < dh; e++)
                            dot += q.getDouble(n, i, h * dh + e) * k.getDouble(n, j, h * dh + e);
                        double score = dot * scale + (causal && j > i ? -1.0e9 : 0.0);
                        scores[(int) j] = score;
                        max = Math.max(max, score);
                    }
                    double sum = 0.0;
                    for (int j = 0; j < kv; j++) {
                        scores[j] = Math.exp(scores[j] - max);
                        sum += scores[j];
                    }
                    for (long e = 0; e < dvh; e++) {
                        double acc = 0.0;
                        for (long j = 0; j < kv; j++)
                            acc += scores[(int) j] / sum * v.getDouble(n, j, h * dvh + e);
                        out.putScalar(new long[]{n, i, h * dvh + e}, acc);
                    }
                }
        return out;
    }

    // ------------------------------------------------------------------------------------------------------------
    // vlm_image_embed, vlm_patch_embed, vlm_2d_position_encode
    // ------------------------------------------------------------------------------------------------------------

    /** The values 1, 2, 3, ... in C order. */
    private static INDArray counting(DataType type, long... shape) {
        long length = 1;
        for (long extent : shape)
            length *= extent;
        // double bounds: the integer-argument overload is linspace(dtype, lower, num, step)
        return Nd4j.linspace(DataType.DOUBLE, 1.0, 1.0, length).reshape('c', shape).castTo(type);
    }

    private static INDArray imageEmbed(INDArray image, int patch) {
        return Nd4j.exec(DynamicCustomOp.builder("vlm_image_embed")
                .addInputs(image)
                .addIntegerArguments(patch, 16)
                .build())[0];
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testImageEmbedReadsItsInputInLogicalCOrderWhateverItsOrder(Nd4jBackend backend) {
        int batch = 2, channels = 3, height = 4, width = 6, patch = 2;
        long patches = (long) (height / patch) * (width / patch);
        long patchDim = (long) channels * patch * patch;
        INDArray image = counting(DataType.DOUBLE, batch, channels, height, width);
        // The shape function allocates a C-ordered [batch, patches, patchDim]: its values are the image's in logical
        // C order, whatever the order the image is stored in.
        INDArray expected = image.reshape('c', batch, patches, patchDim);
        for (char order : new char[]{'c', 'f'}) {
            String what = "vlm_image_embed of a " + order + "-ordered image";
            INDArray actual = imageEmbed(image.dup(order), patch);
            assertArrayEquals(new long[]{batch, patches, patchDim}, actual.shape(), what + ": shape");
            assertEquals(expected, actual, what + ": values");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testImageEmbedRejectsAnInputItCannotTile(Nd4jBackend backend) {
        INDArray image = counting(DataType.FLOAT, 1, 3, 4, 6);
        // a patch that does not divide the image, an empty patch and an input that is not [batch, channels, h, w]
        assertThrows(RuntimeException.class, () -> imageEmbed(image, 4));
        assertThrows(RuntimeException.class, () -> imageEmbed(image, 0));
        assertThrows(RuntimeException.class, () -> imageEmbed(counting(DataType.FLOAT, 3, 4, 6), 2));
    }

    /**
     * vlm_patch_embed's [batch, (cls +) patches, channels * patch * patch]: the (ph, pw) patch, in patch order, holds
     * the image's (c, i, j) at c * patch * patch + i * patch + j; the optional leading classification token is zero.
     */
    private static INDArray patchEmbedReference(INDArray image, int patch, int stride, boolean cls) {
        long batch = image.size(0), channels = image.size(1), height = image.size(2), width = image.size(3);
        long patchesH = (height - patch) / stride + 1, patchesW = (width - patch) / stride + 1;
        INDArray out = Nd4j.zeros(DataType.DOUBLE, batch, patchesH * patchesW + (cls ? 1 : 0),
                channels * patch * patch);
        for (long b = 0; b < batch; b++) {
            long index = cls ? 1 : 0;
            for (long ph = 0; ph < patchesH; ph++) {
                for (long pw = 0; pw < patchesW; pw++, index++) {
                    for (long c = 0; c < channels; c++)
                        for (long i = 0; i < patch; i++)
                            for (long j = 0; j < patch; j++)
                                out.putScalar(new long[]{b, index, (c * patch + i) * patch + j},
                                        image.getDouble(b, c, ph * stride + i, pw * stride + j));
                }
            }
        }
        return out;
    }

    private static DynamicCustomOp patchEmbedOp(INDArray image, int patch, int stride, boolean cls,
                                                INDArray... outputs) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("vlm_patch_embed")
                .addInputs(image)
                .addIntegerArguments(patch, stride, cls ? 1 : 0);
        if (outputs.length > 0)
            builder.addOutputs(outputs);
        return builder.build();
    }

    /** The image's values in one of four layouts: C order, F order, an NHWC array permuted to NCHW, a stepped view. */
    private static INDArray imageLayout(INDArray image, int layout) {
        switch (layout) {
            case 0:
                return image.dup('c');
            case 1:
                return image.dup('f');
            case 2:
                return image.permute(0, 2, 3, 1).dup('c').permute(0, 3, 1, 2);
            default:
                // every second column of a NaN-filled parent: a kernel that ignores the view reads NaN
                long[] shape = image.shape();
                INDArray parent = Nd4j.valueArrayOf(new long[]{shape[0], shape[1], shape[2], 2 * shape[3]},
                        Double.NaN, image.dataType());
                INDArray view = parent.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                        NDArrayIndex.interval(0, 2, 2 * shape[3]));
                view.assign(image);
                return view;
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPatchEmbedOfEveryInputLayout(Nd4jBackend backend) {
        INDArray image = counting(DataType.DOUBLE, 2, 3, 6, 8);
        int patch = 2;
        // non-overlapping patches, and overlapping ones (the stride is below the patch size)
        for (int stride : new int[]{patch, 1}) {
            for (boolean cls : new boolean[]{true, false}) {
                INDArray expected = patchEmbedReference(image, patch, stride, cls);
                for (int layout = 0; layout < 4; layout++) {
                    String what = "vlm_patch_embed stride " + stride + " cls " + cls + " layout " + layout;
                    INDArray actual = Nd4j.exec(patchEmbedOp(imageLayout(image, layout), patch, stride, cls))[0];
                    assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
                    assertEquals(expected, actual, what + ": values");
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPatchEmbedIntoAnOutputOfAnotherFloatType(Nd4jBackend backend) {
        // The loops wrote the input's element type into the output's buffer: a DOUBLE image into a FLOAT output ran
        // past its end, a FLOAT image into a DOUBLE output left every second word unwritten. The values are exact in
        // both types.
        INDArray image = counting(DataType.DOUBLE, 2, 3, 6, 8);
        int patch = 2;
        INDArray expected = patchEmbedReference(image, patch, patch, true);
        for (DataType[] types : new DataType[][]{{DataType.DOUBLE, DataType.FLOAT}, {DataType.FLOAT, DataType.DOUBLE}}) {
            INDArray out = Nd4j.create(types[1], expected.shape());
            Nd4j.exec(patchEmbedOp(image.castTo(types[0]), patch, patch, true, out));
            assertEquals(expected.castTo(types[1]), out, "vlm_patch_embed of " + types[0] + " into " + types[1]);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPatchEmbedRejectsAPatchItCannotPlace(Nd4jBackend backend) {
        INDArray image = counting(DataType.FLOAT, 1, 3, 4, 6);
        // a patch larger than the image, an empty stride and an input that is not [batch, channels, h, w]
        assertThrows(RuntimeException.class, () -> Nd4j.exec(patchEmbedOp(image, 8, 8, true)));
        assertThrows(RuntimeException.class, () -> Nd4j.exec(patchEmbedOp(image, 2, 0, true)));
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(patchEmbedOp(counting(DataType.FLOAT, 3, 4, 6), 2, 2, true)));
    }

    /** vlm_2d_position_encode: input plus, for each patch p < height * width, the sin/cos of its (row, column). */
    private static INDArray positionEncodeReference(INDArray input, int height, int width, double temperature) {
        long batch = input.size(0), patches = input.size(1), dim = input.size(2);
        long half = dim / 2, quarter = half / 2;
        INDArray out = input.dup('c');
        for (long b = 0; b < batch; b++) {
            for (long p = 0; p < patches && p < (long) height * width; p++) {
                double row = p / width, column = p % width;
                for (long i = 0; i < quarter; i++) {
                    double freq = 1.0 / Math.pow(temperature, (2.0 * i) / quarter);
                    out.putScalar(new long[]{b, p, i}, out.getDouble(b, p, i) + Math.sin(row * freq));
                    out.putScalar(new long[]{b, p, quarter + i}, out.getDouble(b, p, quarter + i) + Math.cos(row * freq));
                    out.putScalar(new long[]{b, p, half + i}, out.getDouble(b, p, half + i) + Math.sin(column * freq));
                    out.putScalar(new long[]{b, p, half + quarter + i},
                            out.getDouble(b, p, half + quarter + i) + Math.cos(column * freq));
                }
            }
        }
        return out;
    }

    private static DynamicCustomOp positionEncodeOp(INDArray input, int height, int width, double temperature,
                                                    INDArray... outputs) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("vlm_2d_position_encode")
                .addInputs(input)
                .addIntegerArguments(height, width)
                .addFloatingPointArguments(temperature);
        if (outputs.length > 0)
            builder.addOutputs(outputs);
        return builder.build();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPositionEncodeAddsToItsInputThroughAnyOutputLayout(Nd4jBackend backend) {
        int height = 2, width = 3;
        // more patches than the grid holds: the patches past it keep their input values
        INDArray input = Nd4j.randn(DataType.DOUBLE, 2, 8, 16);
        INDArray expected = positionEncodeReference(input, height, width, 100.0);

        INDArray dense = Nd4j.exec(positionEncodeOp(input, height, width, 100.0))[0];
        assertTrue(expected.equalsWithEps(dense, 1e-12), "dense output: values differ\nexpected=" + expected
                + "\nactual=" + dense);

        // into every second element of the last axis of a sentinel-filled array: the others keep it
        INDArray parent = Nd4j.valueArrayOf(new long[]{2, 8, 32}, 7.0, DataType.DOUBLE);
        INDArray stepped = parent.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 32));
        Nd4j.exec(positionEncodeOp(input, height, width, 100.0, stepped));
        assertTrue(expected.equalsWithEps(stepped.dup('c'), 1e-12), "stepped output: values differ\nexpected="
                + expected + "\nactual=" + stepped.dup('c'));
        INDArray untouched = parent.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(1, 2, 32));
        assertEquals(Nd4j.valueArrayOf(new long[]{2, 8, 16}, 7.0, DataType.DOUBLE), untouched.dup('c'),
                "the elements between the stepped output's must keep their values");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPositionEncodeRejectsAnInputThatIsNotRank3(Nd4jBackend backend) {
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(positionEncodeOp(Nd4j.randn(DataType.FLOAT, 8, 16), 2, 4, 10000.0)));
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(positionEncodeOp(Nd4j.randn(DataType.FLOAT, 1, 2, 8, 16), 2, 4, 10000.0)));
    }
}
