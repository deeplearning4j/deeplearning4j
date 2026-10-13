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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.random.impl.AlphaDropOutBp;
import org.nd4j.linalg.api.ops.random.impl.CustomAlphaDropOut;
import org.nd4j.linalg.api.ops.random.impl.CustomDropOut;
import org.nd4j.linalg.api.ops.random.impl.DropOutBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Element-level contract of the native dropout family (libnd4j ops/declarable/helpers/dropout.h):
 * <pre>
 *   rng        = RandomGenerator(root 3019, node seed)   (node seed 0 -> 1298567341)
 *   n          = C-order linear index, or the coordinates projected onto the right-aligned noise shape
 *   keep(n)    = keepProb &gt;= 1 || relativeT&lt;float&gt;(n) &lt; keepProb   (inverted: keepProb = 1 - p)
 *   dropout    : out = keep ? x : 0 (unscaled), mask = keep ? 1 : 0
 *   alpha      : out = keep ? a*x + b : a*alphaPrime + b
 *   dropout_bp : gradIn = gradOut * mask (gradOut when keepProb == 1)
 *   alpha bp   : gradIn = a * gradOut * mask (a * gradOut when keepProb == 1)
 * </pre>
 * The mask is recomputed here from the generator formula, so every backend must reproduce it exactly.
 */
@NativeTag
public class DropoutFamilyContractTest extends BaseNd4jTestWithBackends {

    private static final long ROOT_SEED = 3019L;
    private static final long DEFAULT_NODE_SEED = 1298567341L;

    /** Mirror of RandomGenerator::xoroshiro32 + relativeT&lt;float&gt; (graph/RandomGenerator.h). */
    private static float relativeFloat(long nodeSeed, long index) {
        long s0 = ROOT_SEED;
        long s1 = nodeSeed != 0 ? nodeSeed : DEFAULT_NODE_SEED;
        s0 ^= (index + 2) * (s1 + 24243287L);
        s1 ^= (index + 2) * (s0 + 723829L);
        int lower = (int) (s1 ^ s0);
        int mixed = Integer.rotateLeft(lower * 0x9E3779BB, 5) * 5;
        return Float.intBitsToFloat(0x3f800000 | (mixed >>> 9)) - 1.0f;
    }

    private static boolean keep(long seed, long n, double keepProb) {
        return keepProb >= 1.0 || (double) relativeFloat(seed, n) < keepProb;
    }

    /** Reference binary mask in C order for an input of {@code shape}; {@code noise} may be null. */
    private static float[] referenceMask(long[] shape, long[] noise, long seed, double keepProb) {
        int rank = shape.length;
        long length = 1;
        for (long d : shape) {
            length *= d;
        }
        float[] mask = new float[(int) length];
        long[] coords = new long[rank];
        for (int linear = 0; linear < length; linear++) {
            long rem = linear;
            for (int d = rank - 1; d >= 0; d--) {
                coords[d] = rem % shape[d];
                rem /= shape[d];
            }
            long n;
            if (noise == null) {
                n = linear;
            } else {
                n = 0;
                for (int d = 0; d < noise.length; d++) {
                    int axis = rank - noise.length + d;
                    n = n * noise[d] + (noise[d] == 1 ? 0 : coords[axis]);
                }
            }
            mask[linear] = keep(seed, n, keepProb) ? 1.0f : 0.0f;
        }
        return mask;
    }

    /** Exact-in-float, non-zero ramp: 1, 1.25, 1.5, ... */
    private static INDArray ramp(long... shape) {
        long length = 1;
        for (long d : shape) {
            length *= d;
        }
        float[] data = new float[(int) length];
        for (int i = 0; i < data.length; i++) {
            data[i] = 1.0f + 0.25f * i;
        }
        return Nd4j.createFromArray(data).reshape(shape);
    }

    private static float[] flat(INDArray array) {
        return array.dup('c').reshape(array.length()).toFloatVector();
    }

    private static int count(float[] mask) {
        int kept = 0;
        for (float m : mask) {
            if (m != 0.0f) {
                kept++;
            }
        }
        return kept;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDropoutMaskMatchesReference(Nd4jBackend backend) {
        long[] shape = {4, 5, 6};
        long seed = 12345L;
        double keepProb = 0.6;
        INDArray x = ramp(shape);

        INDArray[] res = Nd4j.exec(new CustomDropOut(new INDArray[]{x}, false, seed, keepProb));
        assertArrayEquals(shape, res[0].shape());
        assertArrayEquals(shape, res[1].shape());

        float[] expectedMask = referenceMask(shape, null, seed, keepProb);
        assertArrayEquals(expectedMask, flat(res[1]), 0.0f);
        int kept = count(expectedMask);
        assertTrue(kept > 0 && kept < expectedMask.length, "degenerate mask: kept " + kept);

        // Unscaled output: exactly x where kept, exactly 0 where dropped.
        float[] xs = flat(x);
        float[] out = flat(res[0]);
        for (int i = 0; i < xs.length; i++) {
            assertEquals(expectedMask[i] * xs[i], out[i], 0.0f, "element " + i);
        }

        // Inverted: p is the DROP probability, keep = 1 - p -> identical mask.
        INDArray[] inverted = Nd4j.exec(new CustomDropOut(new INDArray[]{x}, true, seed, 1.0 - keepProb));
        assertArrayEquals(referenceMask(shape, null, seed, 1.0 - (1.0 - keepProb)), flat(inverted[1]), 0.0f);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testStridedViewsMatchContiguousRun(Nd4jBackend backend) {
        long seed = 777L;
        double keepProb = 0.5;
        INDArray base = ramp(6, 8, 10);

        // Permuted (non-c strides) input against the same values laid out contiguously.
        INDArray permuted = base.permute(2, 0, 1);
        INDArray[] contiguous = Nd4j.exec(new CustomDropOut(new INDArray[]{permuted.dup('c')}, false, seed, keepProb));
        INDArray[] viaPermuted = Nd4j.exec(new CustomDropOut(new INDArray[]{permuted}, false, seed, keepProb));
        assertEquals(contiguous[0], viaPermuted[0]);
        assertEquals(contiguous[1], viaPermuted[1]);

        // f-order input.
        INDArray[] viaF = Nd4j.exec(new CustomDropOut(new INDArray[]{permuted.dup('f')}, false, seed, keepProb));
        assertEquals(contiguous[0], viaF[0]);
        assertEquals(contiguous[1], viaF[1]);

        // Strided OUTPUT views: every other row of a larger buffer / every other column.
        INDArray outBase = Nd4j.zeros(DataType.FLOAT, 20, 6, 8);
        INDArray maskBase = Nd4j.zeros(DataType.FLOAT, 10, 6, 16);
        INDArray outView = outBase.get(NDArrayIndex.interval(0, 2, 20), NDArrayIndex.all(), NDArrayIndex.all());
        INDArray maskView = maskBase.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 16));
        CustomDropOut intoViews = new CustomDropOut(new INDArray[]{permuted}, false, seed, keepProb);
        intoViews.addOutputArgument(outView, maskView);
        Nd4j.exec(intoViews);
        assertEquals(contiguous[0], outView);
        assertEquals(contiguous[1], maskView);
        // The gaps between the strided output elements are never written.
        assertEquals(0.0, outBase.get(NDArrayIndex.interval(1, 2, 20), NDArrayIndex.all(), NDArrayIndex.all())
                .sumNumber().doubleValue(), 0.0);
        assertEquals(0.0, maskBase.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(1, 2, 16))
                .sumNumber().doubleValue(), 0.0);

        // Sliced (offset + gapped) input view.
        INDArray sliced = base.get(NDArrayIndex.interval(1, 5), NDArrayIndex.all(), NDArrayIndex.interval(2, 9));
        INDArray[] slicedContiguous = Nd4j.exec(new CustomDropOut(new INDArray[]{sliced.dup('c')}, false, seed, keepProb));
        INDArray[] viaSliced = Nd4j.exec(new CustomDropOut(new INDArray[]{sliced}, false, seed, keepProb));
        assertEquals(slicedContiguous[0], viaSliced[0]);
        assertEquals(slicedContiguous[1], viaSliced[1]);
        assertArrayEquals(referenceMask(sliced.shape(), null, seed, keepProb), flat(viaSliced[1]), 0.0f);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNoiseShapeBroadcastsMask(Nd4jBackend backend) {
        long[] shape = {3, 4, 5};
        long seed = 99L;
        double keepProb = 0.5;
        INDArray x = ramp(shape);

        // Right-aligned noise shape [4, 1]: one draw per index of axis 1, broadcast over axes 0 and 2.
        long[] noise = {4, 1};
        INDArray[] res = Nd4j.exec(new CustomDropOut(new INDArray[]{x, Nd4j.createFromArray(noise)}, false, seed, keepProb));
        // The mask has the INPUT shape, not the noise-shape vector's shape.
        assertArrayEquals(shape, res[1].shape());
        assertArrayEquals(shape, res[0].shape());
        assertArrayEquals(referenceMask(shape, noise, seed, keepProb), flat(res[1]), 0.0f);
        INDArray mask = res[1];
        for (int i = 0; i < shape[0]; i++) {
            for (int j = 0; j < shape[1]; j++) {
                for (int k = 0; k < shape[2]; k++) {
                    assertEquals(mask.getFloat(0, j, 0), mask.getFloat(i, j, k), 0.0f);
                }
            }
        }
        assertEquals(x.mul(mask), res[0]);

        // Full-rank noise shape [1, 4, 5]: broadcast over axis 0 only.
        long[] fullNoise = {1, 4, 5};
        INDArray[] full = Nd4j.exec(new CustomDropOut(new INDArray[]{x, Nd4j.createFromArray(fullNoise)}, false, seed, keepProb));
        assertArrayEquals(referenceMask(shape, fullNoise, seed, keepProb), flat(full[1]), 0.0f);
        for (int i = 1; i < shape[0]; i++) {
            assertEquals(full[1].slice(0), full[1].slice(i));
        }
        assertEquals(x.mul(full[1]), full[0]);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDropoutBp(Nd4jBackend backend) {
        long seed = 5L;
        INDArray x = ramp(3, 4);
        INDArray gradOut = ramp(3, 4).muli(-0.5);

        // keep == 1: gradIn is exactly gradOut, whatever mask is supplied.
        INDArray[] keepAll = Nd4j.exec(new DropOutBp(new INDArray[]{x, Nd4j.zeros(DataType.FLOAT, 3, 4), gradOut},
                false, seed, 1.0));
        assertEquals(gradOut, keepAll[0]);
        // inverted with p == 0 is keep == 1 as well.
        INDArray[] invertedKeepAll = Nd4j.exec(new DropOutBp(new INDArray[]{x, Nd4j.zeros(DataType.FLOAT, 3, 4), gradOut},
                true, seed, 0.0));
        assertEquals(gradOut, invertedKeepAll[0]);

        // keep < 1: gradIn = gradOut * forward mask.
        INDArray[] fwd = Nd4j.exec(new CustomDropOut(new INDArray[]{x}, false, seed, 0.5));
        INDArray[] bp = Nd4j.exec(new DropOutBp(new INDArray[]{x, fwd[1], gradOut}, false, seed, 0.5));
        assertEquals(gradOut.mul(fwd[1]), bp[0]);

        // Strided (transposed) gradOut view.
        INDArray gradView = ramp(4, 3).muli(-0.5).transpose();
        INDArray[] bpView = Nd4j.exec(new DropOutBp(new INDArray[]{x, fwd[1], gradView}, false, seed, 0.5));
        assertEquals(gradView.dup('c').mul(fwd[1]), bpView[0]);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAlphaDropoutForwardAndBp(Nd4jBackend backend) {
        long[] shape = {5, 6};
        long seed = 4242L;
        double keepProb = 0.7;
        double alpha = 1.5;
        double beta = -0.25;
        double alphaPrime = -1.7580993408473766;
        INDArray x = ramp(shape);

        INDArray[] res = Nd4j.exec(new CustomAlphaDropOut(x, keepProb, alpha, beta, alphaPrime, seed));
        float[] mask = referenceMask(shape, null, seed, keepProb);
        assertArrayEquals(mask, flat(res[1]), 0.0f);
        int kept = count(mask);
        assertTrue(kept > 0 && kept < mask.length, "degenerate mask: kept " + kept);

        float[] xs = flat(x);
        float[] out = flat(res[0]);
        for (int i = 0; i < xs.length; i++) {
            double expected = mask[i] != 0.0f ? alpha * xs[i] + beta : alpha * alphaPrime + beta;
            assertEquals(expected, out[i], 1e-5, "element " + i);
        }

        // gradIn = alpha * gradOut * mask.
        INDArray gradOut = ramp(shape).muli(0.5);
        INDArray[] bp = Nd4j.exec(new AlphaDropOutBp(new INDArray[]{x, res[1], gradOut}, keepProb, alpha, beta,
                alphaPrime, seed));
        assertTrue(gradOut.mul(res[1]).muli(alpha).equalsWithEps(bp[0], 1e-6));

        // keep == 1: gradIn = alpha * gradOut whatever mask is supplied.
        INDArray[] bpKeepAll = Nd4j.exec(new AlphaDropOutBp(new INDArray[]{x, Nd4j.zeros(DataType.FLOAT, shape), gradOut},
                1.0, alpha, beta, alphaPrime, seed));
        assertTrue(gradOut.mul(alpha).equalsWithEps(bpKeepAll[0], 1e-6));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSameDiffDropoutGradientIsMask(Nd4jBackend backend) {
        long[] shape = {4, 5};
        int seed = 31;
        double keepProb = 0.5;
        INDArray xArr = ramp(shape);
        INDArray weights = ramp(shape).muli(0.5);

        SameDiff sd = SameDiff.create();
        SDVariable in = sd.var("in", xArr);
        SDVariable out = sd.nn().dropout(in, false, seed, keepProb);
        SDVariable loss = out.mul(sd.constant("w", weights)).sum();
        sd.setLossVariables(loss);

        Map<String, INDArray> grads = sd.calculateGradients(null, "in");
        INDArray mask = Nd4j.createFromArray(referenceMask(shape, null, seed, keepProb)).reshape(shape);
        assertEquals(weights.mul(mask), grads.get("in"));
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
