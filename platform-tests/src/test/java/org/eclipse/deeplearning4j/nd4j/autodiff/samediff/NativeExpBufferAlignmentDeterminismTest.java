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

import org.eclipse.deeplearning4j.nd4j.NativeKernelReference;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Exp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Deterministic proof test for the hypothesis raised while investigating MlxElementwiseReduceNormLaneTest's
 * ELEMENTWISE_EXP 1-ULP divergence (index 7, log:3730-3736): that native CPU's Exp is not bit-deterministic
 * across buffer alignment/length -- i.e. that a vectorized libm expf variant and the scalar one disagree by a
 * ULP, and which one a given element goes through depends on the buffer's offset/length. This test calls
 * Nd4j.getExecutioner().exec(new Exp(view)) directly on views of varying buffer offset and length, deliberately
 * bypassing SameDiff/DSP entirely (no graph, no plan, no MLX), so a failure here can only be native Exp itself.
 *
 * Source evidence gathered before writing this test (libnd4j, read directly, not assumed):
 *  - functions::transform::TransformStrict::exec (loops/cpu/transform/transform_strict.cpp:41-51) dispatches to
 *    sd::TransformLoops<X,X,X>::loopTransform (helpers/Loops.h:1017-1152), whose element loop
 *    (helpers/Loops.h:1090-1151) is a single scalar `for (i = span.startX(); i < span.stopX(); i++)` calling
 *    `OpType::op(x[xOffset], extraParams)` once per element via INDEX2COORDS/COORDS2INDEX -- no batching, no
 *    `PRAGMA_OMP_SIMD`, no contiguous-buffer fast path (the only such fast path, lines 1059-1079, is gated on
 *    `isAssignOp` and never taken for Exp).
 *  - simdOps::Exp::op (ops/ops.h) calls sd::math::sd_exp<X,X>, which for a floating X resolves to
 *    sd::math::p_exp<X> (templatemath.h), which for float/double calls plain libm `expf`/`exp`
 *    (platformmath.h) -- one scalar libm call per element, never a vector-math entry point.
 *  - libnd4j/cmake/CompilerOptimizations.cmake:124-127 is the only place this build sets an ISA-widening flag
 *    (`-march=native` / `-mcpu=native`); grepping the whole libnd4j tree for `-ffast-math`, `-funsafe-math-
 *    optimizations`, `-fno-math-errno` and `-fno-trapping-math` (the flags GCC/Clang require before they may
 *    legally replace a scalar libm call observing `errno` with a SIMD/libmvec variant) found zero matches.
 *    Without them, the compiler cannot legally auto-vectorize a loop that calls `expf`/`exp` into a vector-math
 *    entry point, so there is no alignment- or length-dependent vector/scalar split to find.
 * Given that, this test is expected to PASS: native Exp's output bits for a given input value should not depend
 * on where in a buffer (which offset, which view length) that value sits. A failure here would mean the above
 * source reading missed a real vectorization path, and native Exp itself would need to compute every element
 * the same way regardless of alignment/length (no narrowing, no tolerance), on CPU and CUDA alike.
 */
@NativeTag
public class NativeExpBufferAlignmentDeterminismTest extends BaseNd4jTestWithBackends {

    // Every buffer offset (in elements) a view's underlying DataBuffer could start at, within the probed range.
    private static final int[] OFFSETS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

    // Every view length (in elements) probed, 1 .. 33 inclusive (33 = one past a 32-wide SIMD/AVX-512 register
    // count, so both a short tail and a full-plus-tail length are covered).
    private static final int MIN_LENGTH = 1;
    private static final int MAX_LENGTH = 33;

    // A handful of representative probe values: zero, +-1, a subnormal, and ordinary magnitudes in the range
    // sd_exp is actually evaluated at by real rows (rms_norm/softmax/attention inputs are rarely far from 0).
    private static final double[] PROBES_DOUBLE = {
            0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 0.3474999964237213, Double.MIN_NORMAL, 10.0, -10.0
    };
    private static final float[] PROBES_FLOAT = {
            0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 2.0f, -2.0f, 0.3474999964237213f, Float.MIN_NORMAL, 10.0f, -10.0f
    };

    // Backing-buffer filler: deliberately NOT the probe value and NOT a constant across offsets, so a defect
    // that reads a neighbor (it shouldn't -- Exp is a pure per-element op) would also be caught.
    private static double fillerDouble(int position) {
        return 1000.0 + position;
    }

    private static float fillerFloat(int position) {
        return 1000.0f + position;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void expBitExactAcrossBufferOffsetsAndLengthsFloat(Nd4jBackend backend) {
        for (float probe : PROBES_FLOAT) {
            // The reference: the probe evaluated alone, offset 0, length 1 -- the simplest possible placement.
            INDArray referenceIn = Nd4j.createFromArray(new float[]{probe});
            // Native Exp itself (helpers off): with helpers on, nd4j-native serves Exp with oneDNN's eltwise_exp.
            INDArray referenceOut = NativeKernelReference.compute(() -> Nd4j.getExecutioner().exec(new Exp(referenceIn)));
            int referenceBits = Float.floatToRawIntBits(referenceOut.getFloat(0));

            for (int offset : OFFSETS) {
                for (int length = MIN_LENGTH; length <= MAX_LENGTH; length++) {
                    int total = offset + length + 8;
                    float[] backing = new float[total];
                    for (int i = 0; i < total; i++) backing[i] = fillerFloat(i);
                    for (int i = offset; i < offset + length; i++) backing[i] = probe;

                    INDArray full = Nd4j.createFromArray(backing);
                    INDArray view = full.get(NDArrayIndex.interval(offset, offset + length));
                    INDArray out = NativeKernelReference.compute(() -> Nd4j.getExecutioner().exec(new Exp(view)));

                    for (int k = 0; k < length; k++) {
                        int bits = Float.floatToRawIntBits(out.getFloat(k));
                        assertEquals(referenceBits, bits,
                                "Exp(" + probe + ") at buffer offset " + offset + ", view length " + length
                                        + ", element " + k + ": expected raw bits 0x"
                                        + Integer.toHexString(referenceBits) + " (" + referenceOut.getFloat(0)
                                        + ", offset 0 length 1 reference) but got 0x" + Integer.toHexString(bits)
                                        + " (" + out.getFloat(k) + ") -- native Exp is not alignment/length"
                                        + "-deterministic for this input.");
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void expBitExactAcrossBufferOffsetsAndLengthsDouble(Nd4jBackend backend) {
        for (double probe : PROBES_DOUBLE) {
            INDArray referenceIn = Nd4j.createFromArray(new double[]{probe});
            INDArray referenceOut = NativeKernelReference.compute(() -> Nd4j.getExecutioner().exec(new Exp(referenceIn)));
            long referenceBits = Double.doubleToRawLongBits(referenceOut.getDouble(0));

            for (int offset : OFFSETS) {
                for (int length = MIN_LENGTH; length <= MAX_LENGTH; length++) {
                    int total = offset + length + 8;
                    double[] backing = new double[total];
                    for (int i = 0; i < total; i++) backing[i] = fillerDouble(i);
                    for (int i = offset; i < offset + length; i++) backing[i] = probe;

                    INDArray full = Nd4j.createFromArray(backing);
                    INDArray view = full.get(NDArrayIndex.interval(offset, offset + length));
                    INDArray out = NativeKernelReference.compute(() -> Nd4j.getExecutioner().exec(new Exp(view)));

                    for (int k = 0; k < length; k++) {
                        long bits = Double.doubleToRawLongBits(out.getDouble(k));
                        assertEquals(referenceBits, bits,
                                "Exp(" + probe + ") at buffer offset " + offset + ", view length " + length
                                        + ", element " + k + ": expected raw bits 0x"
                                        + Long.toHexString(referenceBits) + " (" + referenceOut.getDouble(0)
                                        + ", offset 0 length 1 reference) but got 0x" + Long.toHexString(bits)
                                        + " (" + out.getDouble(k) + ") -- native Exp is not alignment/length"
                                        + "-deterministic for this input.");
                    }
                }
            }
        }
    }
}
