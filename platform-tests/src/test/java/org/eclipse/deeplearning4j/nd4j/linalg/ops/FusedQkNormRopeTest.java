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
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedQkNormRope;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * fused_qk_norm_rope: per-head RMSNorm + RoPE of the queries and the keys in one pass. Each output must be
 * bit-identical to {@code fused_rope(rms_norm(heads, gamma, epsilon))} on the same backend -- the composition the
 * KernelSpec composite row (kFusedQkNormRopeGraph) lowers and the reference harness replays -- for every operand
 * layout, storage and gamma type, rope type, rotated width and start-position form, with a different head count and
 * type for the keys than the queries. A double-precision reference of the same math guards the composition itself.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class FusedQkNormRopeTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FLOAT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.FLOAT16, DataType.BFLOAT16};
    private static final double EPSILON = 1e-5;
    private static final double BASE = 10000.0;
    private static final double SCALE = 0.5;
    private static final int LAYOUTS = 6;

    @Override
    public char ordering() {
        return 'c';
    }

    /** Values of the given type, uniform in [lo, hi): generated in FLOAT (DOUBLE for DOUBLE) and rounded to the type. */
    private static INDArray random(DataType type, long seed, double lo, double hi, long... shape) {
        Nd4j.getRandom().setSeed(seed);
        DataType generated = type == DataType.DOUBLE ? DataType.DOUBLE : DataType.FLOAT;
        INDArray values = Nd4j.rand(generated, shape).muli(hi - lo).addi(lo);
        return values.dataType() == type ? values : values.castTo(type);
    }

    /** Layouts of one [batch, seq, heads, dim] array, numbered 0 to 5. */
    private static INDArray heads(int layout, DataType type, long seed, long batch, long seq, long heads, long dim) {
        switch (layout) {
            case 0: // dense C order
                return random(type, seed, -2, 3, batch, seq, heads, dim);
            case 1: // F order
                return random(type, seed, -2, 3, batch, seq, heads, dim).dup('f');
            case 2: // [batch, heads, seq, dim] permuted to [batch, seq, heads, dim]
                return random(type, seed, -2, 3, batch, heads, seq, dim).permute(0, 2, 1, 3);
            case 3: // every second element of the last dimension
                return random(type, seed, -2, 3, batch, seq, heads, 2 * dim).get(NDArrayIndex.all(), NDArrayIndex.all(),
                        NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * dim));
            case 4: // a nonzero base offset, dense strides
                return random(type, seed, -2, 3, batch + 2, seq, heads, dim).get(NDArrayIndex.interval(1, 1 + batch),
                        NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all());
            default: // fully reversed axes
                return random(type, seed, -2, 3, dim, heads, seq, batch).permute(3, 2, 1, 0);
        }
    }

    /** A gamma of the given type; every second element of a longer vector for odd seeds. */
    private static INDArray gamma(DataType type, long seed, long dim) {
        if (seed % 2 == 0) return random(type, seed, 0.5, 1.5, dim);
        return random(type, seed, 0.5, 1.5, 2 * dim).get(NDArrayIndex.interval(0, 2, 2 * dim));
    }

    private static FusedQkNormRope fused(INDArray q, INDArray k, INDArray gq, INDArray gk, INDArray position,
                                         int ropeType, int start, int rotaryDims) {
        return new FusedQkNormRope(q, k, gq, gk, position, ropeType, start, rotaryDims, EPSILON, BASE, SCALE);
    }

    /** The op's contract: fused_rope over rms_norm's stored output, the two ops in turn. */
    private static INDArray normThenRope(INDArray heads, INDArray gamma, INDArray position, int ropeType, int start,
                                         int rotaryDims) {
        INDArray normalized = Nd4j.exec(new RmsNorm(heads, gamma, EPSILON))[0];
        return Nd4j.exec(new FusedRoPE(normalized, null, position, position == null ? start : 0, ropeType, BASE, SCALE,
                rotaryDims))[0];
    }

    /** The same math in double: x / sqrt(mean(x^2) + eps) * gamma, then the rotation of fused_rope. */
    private static double[] reference(INDArray heads, INDArray gamma, int ropeType, long start, int rotaryDims) {
        int batch = (int) heads.size(0), seq = (int) heads.size(1), count = (int) heads.size(2), dim = (int) heads.size(3);
        int rotate = rotaryDims > 0 && rotaryDims < dim ? rotaryDims : dim;
        int half = rotate / 2;
        double[] in = heads.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] g = gamma.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] out = new double[in.length];
        for (int b = 0; b < batch; b++) {
            for (int s = 0; s < seq; s++) {
                for (int h = 0; h < count; h++) {
                    int offset = ((b * seq + s) * count + h) * dim;
                    double sumSq = 0;
                    for (int i = 0; i < dim; i++) sumSq += in[offset + i] * in[offset + i];
                    double inv = 1.0 / Math.sqrt(sumSq / dim + EPSILON);
                    double[] normalized = new double[dim];
                    for (int i = 0; i < dim; i++) normalized[i] = in[offset + i] * inv * g[i];
                    System.arraycopy(normalized, 0, out, offset, dim);
                    for (int p = 0; p < half; p++) {
                        double theta = (start + s) * SCALE / Math.pow(BASE, 2.0 * p / rotate);
                        int first = ropeType == 1 ? 2 * p : p;
                        int second = ropeType == 1 ? 2 * p + 1 : p + half;
                        out[offset + first] = normalized[first] * Math.cos(theta) - normalized[second] * Math.sin(theta);
                        out[offset + second] = normalized[first] * Math.sin(theta) + normalized[second] * Math.cos(theta);
                    }
                }
            }
        }
        return out;
    }

    /** One rounding of the normalized value and one of the rotated value, in the storage type. */
    private static double tolerance(DataType type) {
        switch (type) {
            case DOUBLE:
                return 1e-10;
            case FLOAT:
                return 1e-4;
            case HALF:
                return 8e-3;
            default:
                return 6e-2;
        }
    }

    private static void assertBitIdentical(String label, INDArray expected, INDArray actual) {
        assertEquals(expected.dataType(), actual.dataType(), label + " type");
        assertEquals(Arrays.toString(expected.shape()), Arrays.toString(actual.shape()), label + " shape");
        assertArrayEquals(expected.dup('c').data().asDouble(), actual.dup('c').data().asDouble(), label);
    }

    private static void assertClose(String label, double[] expected, INDArray actual, double tolerance) {
        double[] values = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        assertEquals(expected.length, values.length, label + " length");
        for (int i = 0; i < expected.length; i++)
            assertEquals(expected[i], values[i], tolerance * Math.max(1.0, Math.abs(expected[i])), label + " at " + i);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void matchesRmsNormThenFusedRopeForEveryLayoutAndType(Nd4jBackend backend) {
        for (DataType type : FLOAT_TYPES) {
            for (DataType gammaType : new DataType[]{type, DataType.FLOAT, DataType.DOUBLE}) {
                for (int layout = 0; layout < LAYOUTS; layout++) {
                    // three query heads over two key heads (grouped-query attention)
                    INDArray q = heads(layout, type, 10 + layout, 2, 3, 3, 16);
                    INDArray k = heads((layout + 1) % LAYOUTS, type, 20 + layout, 2, 3, 2, 16);
                    INDArray gq = gamma(gammaType, 30 + layout, 16);
                    INDArray gk = gamma(gammaType, 31 + layout, 16);
                    for (int ropeType = 0; ropeType <= 2; ropeType++) {
                        for (int rotaryDims : new int[]{0, 8}) {
                            String label = type + " gamma " + gammaType + " layout " + layout + " rope type "
                                    + ropeType + " rotary dims " + rotaryDims;
                            INDArray[] out = Nd4j.exec(fused(q, k, gq, gk, null, ropeType, 5, rotaryDims));
                            assertEquals(2, out.length, label + " outputs");
                            assertBitIdentical(label + " query", normThenRope(q, gq, null, ropeType, 5, rotaryDims),
                                    out[0]);
                            assertBitIdentical(label + " key", normThenRope(k, gk, null, ropeType, 5, rotaryDims),
                                    out[1]);
                            assertClose(label + " query reference", reference(q, gq, ropeType, 5, rotaryDims), out[0],
                                    tolerance(type));
                        }
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void startPositionTensorOfEveryType(Nd4jBackend backend) {
        INDArray q = heads(0, DataType.FLOAT, 40, 1, 4, 2, 16);
        INDArray k = heads(2, DataType.FLOAT, 41, 1, 4, 1, 16);
        INDArray gq = gamma(DataType.FLOAT, 42, 16);
        INDArray gk = gamma(DataType.FLOAT, 43, 16);
        for (DataType positionType : new DataType[]{DataType.INT64, DataType.INT32, DataType.INT16, DataType.UINT8,
                DataType.FLOAT, DataType.DOUBLE}) {
            for (int ropeType = 0; ropeType <= 1; ropeType++) {
                String label = "position " + positionType + " rope type " + ropeType;
                INDArray position = Nd4j.scalar(DataType.INT64, 7L).castTo(positionType);
                // the position tensor replaces the iArg start, which is set to something else here
                INDArray[] out = Nd4j.exec(fused(q, k, gq, gk, position, ropeType, 3, 0));
                assertBitIdentical(label + " query", normThenRope(q, gq, position, ropeType, 0, 0), out[0]);
                assertBitIdentical(label + " key", normThenRope(k, gk, position, ropeType, 0, 0), out[1]);
                assertClose(label + " query reference", reference(q, gq, ropeType, 7, 0), out[0],
                        tolerance(DataType.FLOAT));
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void queriesAndKeysOfDifferentTypes(Nd4jBackend backend) {
        INDArray q = heads(0, DataType.FLOAT16, 50, 2, 3, 4, 32);
        INDArray k = heads(1, DataType.FLOAT, 51, 2, 3, 2, 32);
        INDArray gq = gamma(DataType.BFLOAT16, 52, 32);
        INDArray gk = gamma(DataType.DOUBLE, 53, 32);
        INDArray[] out = Nd4j.exec(fused(q, k, gq, gk, null, 1, 11, 16));
        assertBitIdentical("half query", normThenRope(q, gq, null, 1, 11, 16), out[0]);
        assertBitIdentical("float key", normThenRope(k, gk, null, 1, 11, 16), out[1]);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void intoCallerProvidedOutputs(Nd4jBackend backend) {
        for (DataType type : FLOAT_TYPES) {
            INDArray q = heads(0, type, 60, 2, 3, 2, 16);
            INDArray k = heads(0, type, 61, 2, 3, 2, 16);
            INDArray gq = gamma(type, 62, 16);
            INDArray gk = gamma(type, 64, 16);
            // an F-ordered query output and a stepped key output, both written in place
            INDArray queryOut = Nd4j.zeros(type, 2, 3, 2, 16).dup('f');
            INDArray keyParent = Nd4j.valueArrayOf(new long[]{2, 3, 2, 32}, 7.0, type);
            INDArray keyOut = keyParent.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                    NDArrayIndex.interval(0, 2, 32));
            FusedQkNormRope op = fused(q, k, gq, gk, null, 0, 2, 0);
            op.addOutputArgument(queryOut, keyOut);
            Nd4j.exec(op);
            assertBitIdentical(type + " query", normThenRope(q, gq, null, 0, 2, 0), queryOut);
            assertBitIdentical(type + " key", normThenRope(k, gk, null, 0, 2, 0), keyOut);
            // the odd columns between the stepped key output's elements are untouched
            double[] untouched = keyParent.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                    NDArrayIndex.interval(1, 2, 32)).dup('c').data().asDouble();
            for (double value : untouched) assertEquals(7.0, value, type + " untouched key column");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void outputsAreDenseArrays(Nd4jBackend backend) {
        INDArray q = heads(3, DataType.FLOAT, 70, 2, 3, 2, 16);
        INDArray k = heads(5, DataType.FLOAT, 71, 2, 3, 2, 16);
        List<DataBuffer> shapes = Nd4j.getExecutioner().calculateOutputShape(
                fused(q, k, gamma(DataType.FLOAT, 72, 16), gamma(DataType.FLOAT, 74, 16), null, 0, 0, 0));
        assertEquals(2, shapes.size(), "outputs");
        for (DataBuffer shape : shapes) {
            long[] info = shape.asLong();
            long[] dims = Shape.shape(info);
            long[] strides = Shape.stride(info);
            long length = 1, farthest = 0;
            for (int i = 0; i < dims.length; i++) {
                length *= dims[i];
                farthest += (dims[i] - 1) * strides[i];
            }
            assertEquals(length - 1, farthest, "a fresh output addresses exactly its own elements");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void rejectsContractViolations(Nd4jBackend backend) {
        INDArray q = heads(0, DataType.FLOAT, 80, 2, 3, 2, 16);
        INDArray k = heads(0, DataType.FLOAT, 81, 2, 3, 2, 16);
        INDArray g = gamma(DataType.FLOAT, 82, 16);
        // an odd rotated width leaves one element of it unrotated and unwritten
        assertThrows(RuntimeException.class, () -> Nd4j.exec(fused(q, k, g, g, null, 0, 0, 7)));
        // an odd head width rotated whole
        INDArray odd = heads(0, DataType.FLOAT, 83, 2, 3, 2, 15);
        INDArray oddGamma = gamma(DataType.FLOAT, 84, 15);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(fused(odd, odd, oddGamma, oddGamma, null, 0, 0, 0)));
        // a gamma of another length than head_dim
        INDArray shortGamma = gamma(DataType.FLOAT, 86, 8);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(fused(q, k, shortGamma, g, null, 0, 0, 0)));
        assertThrows(RuntimeException.class, () -> Nd4j.exec(fused(q, k, g, shortGamma, null, 0, 0, 0)));
        // keys of another head width or sequence length than the queries
        INDArray wideKeys = heads(0, DataType.FLOAT, 87, 2, 3, 2, 32);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(fused(q, wideKeys, g, g, null, 0, 0, 0)));
        INDArray longKeys = heads(0, DataType.FLOAT, 88, 2, 4, 2, 16);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(fused(q, longKeys, g, g, null, 0, 0, 0)));
        // rank 3 queries
        INDArray rank3 = random(DataType.FLOAT, 89, -1, 1, 2, 3, 16);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(fused(rank3, k, g, g, null, 0, 0, 0)));
        // an unknown rope type, a negative epsilon, and a position that is neither scalar nor rank-1 [batch]
        assertThrows(RuntimeException.class, () -> Nd4j.exec(fused(q, k, g, g, null, 3, 0, 0)));
        assertThrows(RuntimeException.class, () -> Nd4j.exec(
                new FusedQkNormRope(q, k, g, g, null, 0, 0, 0, -1.0, BASE, SCALE)));
        INDArray wrongLengthPositions = Nd4j.createFromArray(1L, 2L, 3L);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(fused(q, k, g, g, wrongLengthPositions, 0, 0, 0)));
        INDArray rank2Positions = Nd4j.createFromArray(new long[][]{{1L, 2L}});
        assertThrows(RuntimeException.class, () -> Nd4j.exec(fused(q, k, g, g, rank2Positions, 0, 0, 0)));
    }
}
