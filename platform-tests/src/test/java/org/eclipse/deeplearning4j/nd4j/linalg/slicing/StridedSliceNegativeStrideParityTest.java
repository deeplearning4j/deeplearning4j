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

package org.eclipse.deeplearning4j.nd4j.linalg.slicing;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Reverse;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Parity test for native {@code strided_slice} / {@code strided_slice_bp} with negative per-axis
 * strides.
 *
 * <p>Root cause (see {@code libnd4j/include/ops/declarable/generic/tensor/strided_slice.cpp}):
 * the forward op's copy path and the backward op's scatter path both resolved their sub-array
 * shapeInfo/offset through {@code shape::calcSubArrShapeInfoAndOffset}
 * ({@code libnd4j/include/helpers/shape.h}), which (a) treats a negative dense-triplet value as a
 * Python-style wrap ({@code idx + size + 1}) and (b) treats {@code begin == end} as "whole
 * dimension". Neither convention matches what {@code _preprocess_strided_slice} actually emits:
 * begin/end there are already-resolved concrete coordinates (end may legitimately be {@code -1},
 * meaning "one below index 0", exactly when the axis stride is negative), and
 * {@code begin == end} always means an empty (size-0) axis. Routing a negative-stride triplet
 * through the shared helper silently collapsed that axis to size 1.
 *
 * <p>Both call sites use a local
 * {@code calcStridedSliceSubArrShapeInfoAndOffset} helper that keeps the triplet's sign when
 * building the sub-array stride, while remaining bit-identical to the shared generic-shape
 * helper for every positive-stride case.
 *
 * <p>This test is deliberately independent of {@code _preprocess_strided_slice}: every expected
 * value is derived by a from-scratch re-implementation of TF {@code strided_slice} dense-spec
 * resolution ({@link #resolveDense}), and every expected array is built using ONLY two other,
 * separately-implemented native ops - plain {@code NDArrayIndex.interval} (ascending/positive
 * stride) sub-array extraction, and the {@code reverse} op for axes that need a sign flip - never
 * the op under test. Comparisons are exact raw-storage-byte comparisons
 * ({@link #assertRawBitEqual}), so NaN payloads, signed zero, and low mantissa bits are all part
 * of the contract, not just numeric equality.
 */
@NativeTag
@Tag(TagNames.NDARRAY_INDEXING)
class StridedSliceNegativeStrideParityTest {

    private static final DataType[] ALL_DTYPES = {
            DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.INT32, DataType.INT64,
            DataType.BOOL
    };

    private Environment env;
    private boolean previousHelpersAllowed;
    private boolean previousDspEnabled;

    @BeforeEach
    void disableHelpersAndDsp() {
        env = Nd4j.getEnvironment();
        previousHelpersAllowed = env.helpersAllowed();
        previousDspEnabled = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
    }

    @AfterEach
    void restoreHelpersAndDsp() {
        env.allowHelpers(previousHelpersAllowed);
        InferenceSession.setDynamicShapePlanEnabled(previousDspEnabled);
    }

    // ------------------------------------------------------------------------------------------
    // Case description
    // ------------------------------------------------------------------------------------------

    private static final class Case {
        final String description;
        final long[] inputShape;
        final long[] begin;
        final long[] end;
        final long[] stride;
        final int beginMask;
        final int ellipsisMask;
        final int endMask;
        final int newAxisMask;
        final int shrinkAxisMask;

        Case(String description, long[] inputShape, long[] begin, long[] end, long[] stride,
             int beginMask, int ellipsisMask, int endMask, int newAxisMask, int shrinkAxisMask) {
            this.description = description;
            this.inputShape = inputShape;
            this.begin = begin;
            this.end = end;
            this.stride = stride;
            this.beginMask = beginMask;
            this.ellipsisMask = ellipsisMask;
            this.endMask = endMask;
            this.newAxisMask = newAxisMask;
            this.shrinkAxisMask = shrinkAxisMask;
        }

        @Override
        public String toString() {
            return description;
        }
    }

    private static List<Case> coreCases() {
        List<Case> cases = new ArrayList<>();

        // Exact repro: begin_mask/end_mask set on every axis of a [4,6] array, both strides
        // negative. Old code collapsed [4,6] -> [1,1]; correct result is [4,3].
        cases.add(new Case("exact repro: begin/end masked on both axes, both strides negative",
                new long[]{4, 6}, new long[]{0, 0}, new long[]{0, 0}, new long[]{-1, -2},
                0b11, 0, 0b11, 0, 0));

        cases.add(new Case("single negative-stride axis, positive neighbor",
                new long[]{4, 6}, new long[]{3, 1}, new long[]{0, 5}, new long[]{-1, 1},
                0, 0, 0, 0, 0));

        cases.add(new Case("both axes negative stride, explicit begin/end",
                new long[]{4, 6}, new long[]{3, 5}, new long[]{0, 1}, new long[]{-1, -2},
                0, 0, 0, 0, 0));

        // begin=-1, end=-5, stride=-2 on a size-4 axis
        // (-1 -> 3, -5 -> -1 after +4 wraparound) selects indices {3,1}.
        cases.add(new Case("explicit negative begin/end (begin=-1,end=-5,stride=-2)",
                new long[]{4}, new long[]{-1}, new long[]{-5}, new long[]{-2},
                0, 0, 0, 0, 0));

        cases.add(new Case("end_mask only, negative stride (reverse to index 0)",
                new long[]{5}, new long[]{3}, new long[]{0}, new long[]{-1},
                0, 0, 1, 0, 0));

        cases.add(new Case("begin_mask only, negative stride (start from the last index)",
                new long[]{5}, new long[]{0}, new long[]{1}, new long[]{-1},
                1, 0, 0, 0, 0));

        cases.add(new Case("shrink_axis on axis 0, negative stride on neighbor axis 1",
                new long[]{3, 5}, new long[]{1, 4}, new long[]{0, 0}, new long[]{1, -1},
                0, 0, 0, 0, 0b01));

        cases.add(new Case("rank-3 mixed-sign strides",
                new long[]{3, 4, 5}, new long[]{0, 3, 0}, new long[]{3, 0, 5}, new long[]{2, -2, 1},
                0, 0, 0, 0, 0));

        cases.add(new Case("positive-stride regression, stride 1",
                new long[]{4, 6}, new long[]{1, 1}, new long[]{3, 5}, new long[]{1, 1},
                0, 0, 0, 0, 0));

        cases.add(new Case("positive-stride regression, stride 2",
                new long[]{4, 6}, new long[]{0, 0}, new long[]{4, 6}, new long[]{2, 2},
                0, 0, 0, 0, 0));

        return cases;
    }

    static Stream<Arguments> forwardCases() {
        Stream.Builder<Arguments> out = Stream.builder();
        for (Case c : coreCases())
            for (DataType dtype : ALL_DTYPES)
                out.add(Arguments.of(c, dtype));
        return out.build();
    }

    static Stream<Arguments> bpCases() {
        List<Case> all = coreCases();
        List<Case> subset = new ArrayList<>();
        for (Case c : all) {
            if (c.description.startsWith("exact repro")
                    || c.description.startsWith("both axes negative stride")
                    || c.description.startsWith("shrink_axis")
                    || c.description.startsWith("rank-3")
                    || c.description.startsWith("positive-stride regression, stride 1")) {
                subset.add(c);
            }
        }
        Stream.Builder<Arguments> out = Stream.builder();
        for (Case c : subset)
            for (DataType dtype : ALL_DTYPES)
                out.add(Arguments.of(c, dtype));
        return out.build();
    }

    static Stream<Arguments> structuralCases() {
        Stream.Builder<Arguments> out = Stream.builder();
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.INT32}) {
            out.add(Arguments.of("new_axis combined with negative stride", dtype));
            out.add(Arguments.of("F-order input (dup('f'))", dtype));
            out.add(Arguments.of("offset/stepped view input", dtype));
            out.add(Arguments.of("ellipsis expands the trailing axis", dtype));
        }
        return out.build();
    }

    // ------------------------------------------------------------------------------------------
    // Independent oracle: TF strided_slice dense-spec resolution, re-derived from scratch.
    // ------------------------------------------------------------------------------------------

    private static final class Dense {
        final long[] begin;
        final long[] end;
        final long[] stride;
        final long[] outputShape;

        Dense(long[] begin, long[] end, long[] stride, long[] outputShape) {
            this.begin = begin;
            this.end = end;
            this.stride = stride;
            this.outputShape = outputShape;
        }
    }

    private static long sliceSize(long b, long e, long s) {
        // An interval running against the stride direction selects nothing.
        if (b == e || (e - b < 0) != (s < 0)) return 0;
        long interval = Math.abs(e - b);
        long absStride = Math.abs(s);
        return (interval + absStride - 1) / absStride;
    }

    /**
     * Resolves a TF-style sparse strided_slice spec (begin/end/stride arrays sized to the number
     * of sparse dims, plus the five bit masks) into one (begin,end,stride) triplet per INPUT axis
     * plus the final output shape. Written independently from, and without reference to,
     * {@code _preprocess_strided_slice} in strided_slice.cpp.
     */
    private static Dense resolveDense(long[] inputShape, long[] begin, long[] end, long[] stride,
                                       int beginMask, int ellipsisMask, int endMask, int newAxisMask,
                                       int shrinkAxisMask) {
        int inputRank = inputShape.length;
        int sparseRank = begin.length;

        int ellipsisBit = -1;
        for (int d = 0; d < sparseRank; d++) {
            if (((ellipsisMask >> d) & 1) != 0) {
                ellipsisBit = d;
                break;
            }
        }
        int numNewAxis = 0;
        for (int d = 0; d < sparseRank; d++)
            if (((newAxisMask >> d) & 1) != 0) numNewAxis++;

        boolean hasEllipsis = ellipsisBit >= 0;
        int numRealSparseDims = sparseRank - numNewAxis - (hasEllipsis ? 1 : 0);
        boolean needsImplicitEllipsis = !hasEllipsis && numRealSparseDims < inputRank;
        int ellipsisSpan = (hasEllipsis || needsImplicitEllipsis) ? (inputRank - numRealSparseDims) : 0;

        long[] denseBegin = new long[inputRank];
        long[] denseEnd = new long[inputRank];
        long[] denseStride = new long[inputRank];
        List<Long> outShape = new ArrayList<>();
        int inAxis = 0;

        for (int d = 0; d < sparseRank; d++) {
            if (((newAxisMask >> d) & 1) != 0) {
                outShape.add(1L);
                continue;
            }
            if (d == ellipsisBit) {
                for (int k = 0; k < ellipsisSpan; k++) {
                    denseBegin[inAxis] = 0;
                    denseEnd[inAxis] = inputShape[inAxis];
                    denseStride[inAxis] = 1;
                    outShape.add(inputShape[inAxis]);
                    inAxis++;
                }
                continue;
            }

            long dimSize = inputShape[inAxis];
            long s = stride[d];
            boolean shrink = ((shrinkAxisMask >> d) & 1) != 0;
            long b;
            long e;
            if (shrink) {
                b = begin[d];
                if (b < 0) b += dimSize;
                e = b + 1;
                s = 1;
            } else {
                // TF semantics: an explicit index wraps once, then clamps to [0, dim] for a
                // positive stride or [-1, dim - 1] for a negative one (-1 = "before index 0").
                long low = s > 0 ? 0 : -1;
                long high = s > 0 ? dimSize : dimSize - 1;
                if (((beginMask >> d) & 1) != 0) {
                    b = s > 0 ? 0 : dimSize - 1;
                } else {
                    b = begin[d];
                    if (b < 0) b += dimSize;
                    b = Math.max(low, Math.min(high, b));
                }
                if (((endMask >> d) & 1) != 0) {
                    e = s > 0 ? dimSize : -1;
                } else {
                    e = end[d];
                    if (e < 0) e += dimSize;
                    e = Math.max(low, Math.min(high, e));
                }
            }
            denseBegin[inAxis] = b;
            denseEnd[inAxis] = e;
            denseStride[inAxis] = s;
            if (!shrink) outShape.add(sliceSize(b, e, s));
            inAxis++;
        }

        if (needsImplicitEllipsis) {
            for (int k = 0; k < ellipsisSpan; k++) {
                denseBegin[inAxis] = 0;
                denseEnd[inAxis] = inputShape[inAxis];
                denseStride[inAxis] = 1;
                outShape.add(inputShape[inAxis]);
                inAxis++;
            }
        }
        while (inAxis < inputRank) {
            denseBegin[inAxis] = 0;
            denseEnd[inAxis] = inputShape[inAxis];
            denseStride[inAxis] = 1;
            outShape.add(inputShape[inAxis]);
            inAxis++;
        }

        long[] outArr = new long[outShape.size()];
        for (int i = 0; i < outArr.length; i++) outArr[i] = outShape.get(i);
        return new Dense(denseBegin, denseEnd, denseStride, outArr);
    }

    /**
     * Builds, for every input axis, an ascending (ie. positive-direction) {@link NDArrayIndex}
     * interval selecting exactly the elements the dense spec selects for that axis, and records
     * which axes need a sign-flip ({@link Reverse}) afterward to restore TF ordering.
     */
    private static INDArrayIndex[] ascendingIndices(Dense d, List<Integer> axesToReverseOut) {
        int rank = d.begin.length;
        INDArrayIndex[] idx = new INDArrayIndex[rank];
        for (int ax = 0; ax < rank; ax++) {
            long b = d.begin[ax];
            long e = d.end[ax];
            long s = d.stride[ax];
            long size = sliceSize(b, e, s);
            if (s > 0) {
                idx[ax] = NDArrayIndex.interval(b, s, b + (size - 1) * s + 1, false);
            } else {
                long absS = -s;
                long low = b - (size - 1) * absS;
                idx[ax] = NDArrayIndex.interval(low, absS, low + (size - 1) * absS + 1, false);
                axesToReverseOut.add(ax);
            }
        }
        return idx;
    }

    private static boolean selectsNothing(Dense d) {
        for (long size : fullRankShapeOf(d)) if (size == 0) return true;
        return false;
    }

    private static long[] fullRankShapeOf(Dense d) {
        long[] shape = new long[d.begin.length];
        for (int ax = 0; ax < shape.length; ax++) shape[ax] = sliceSize(d.begin[ax], d.end[ax], d.stride[ax]);
        return shape;
    }

    /**
     * Applies a sign-flip to each listed axis by chaining independent single-axis {@link Reverse}
     * calls rather than passing all axes to one multi-axis invocation. Per-axis reversals commute,
     * so chaining is mathematically identical to a single joint call while not depending on the
     * native op's multi-dimension argument handling - keeping the oracle's only dependency on
     * production code as narrow as possible.
     */
    private static INDArray reverseAxesChained(INDArray in, List<Integer> axes) {
        INDArray cur = in;
        for (int axis : axes)
            cur = Nd4j.exec(new Reverse(cur, (long) axis))[0];
        return cur;
    }

    /**
     * Independent expected-forward-result oracle. Uses only {@link NDArrayIndex#interval} (plain
     * ascending sub-array extraction) and the separately-implemented {@code reverse} op - never
     * strided_slice itself.
     */
    private static INDArray oracleForward(INDArray input, long[] begin, long[] end, long[] stride,
                                           int beginMask, int ellipsisMask, int endMask, int newAxisMask,
                                           int shrinkAxisMask) {
        Dense d = resolveDense(input.shape(), begin, end, stride, beginMask, ellipsisMask, endMask,
                newAxisMask, shrinkAxisMask);
        // An empty selection on any axis has no element to index; the result is the empty
        // output shape itself.
        if (selectsNothing(d)) return Nd4j.create(input.dataType(), d.outputShape);
        List<Integer> reverseAxes = new ArrayList<>();
        INDArrayIndex[] idx = ascendingIndices(d, reverseAxes);

        INDArray ascending = input.get(idx);
        INDArray fullRank = reverseAxesChained(ascending, reverseAxes);
        return fullRank.reshape(d.outputShape);
    }

    /**
     * Independent expected-gradient-scatter oracle for strided_slice_bp: un-reverses epsNext back
     * into ascending order per axis, then writes it into a zero-filled array of the original input
     * shape via a plain view {@code .assign(...)} - never strided_slice_bp itself.
     */
    private static INDArray oracleScatter(long[] inputShape, DataType dtype, INDArray epsNext, long[] begin,
                                           long[] end, long[] stride, int beginMask, int ellipsisMask,
                                           int endMask, int newAxisMask, int shrinkAxisMask) {
        Dense d = resolveDense(inputShape, begin, end, stride, beginMask, ellipsisMask, endMask,
                newAxisMask, shrinkAxisMask);
        // Nothing was selected, so no gradient flows back: gradI is all zeros.
        if (selectsNothing(d)) return Nd4j.create(dtype, inputShape);
        List<Integer> reverseAxes = new ArrayList<>();
        INDArrayIndex[] idx = ascendingIndices(d, reverseAxes);

        long[] fullRankShape = fullRankShapeOf(d);
        INDArray fullRankEps = epsNext.reshape(fullRankShape);
        INDArray ascendingEps = reverseAxesChained(fullRankEps, reverseAxes);

        INDArray zero = Nd4j.create(dtype, inputShape);
        zero.get(idx).assign(ascendingEps);
        return zero;
    }

    // ------------------------------------------------------------------------------------------
    // Native op invocation (imperative, DSP + helpers off - see disableHelpersAndDsp()).
    // ------------------------------------------------------------------------------------------

    private static long[] buildIArgs(int beginMask, int ellipsisMask, int endMask, int newAxisMask,
                                      int shrinkAxisMask, long[] begin, long[] end, long[] stride) {
        long[] out = new long[5 + begin.length + end.length + stride.length];
        out[0] = beginMask;
        out[1] = ellipsisMask;
        out[2] = endMask;
        out[3] = newAxisMask;
        out[4] = shrinkAxisMask;
        int p = 5;
        for (long b : begin) out[p++] = b;
        for (long e : end) out[p++] = e;
        for (long s : stride) out[p++] = s;
        return out;
    }

    private static INDArray execForward(INDArray input, long[] begin, long[] end, long[] stride,
                                         int beginMask, int ellipsisMask, int endMask, int newAxisMask,
                                         int shrinkAxisMask) {
        long[] iArgs = buildIArgs(beginMask, ellipsisMask, endMask, newAxisMask, shrinkAxisMask, begin, end, stride);
        DynamicCustomOp op = DynamicCustomOp.builder("strided_slice")
                .addInputs(input)
                .addIntegerArguments(iArgs)
                .build();
        return Nd4j.exec(op)[0];
    }

    private static INDArray execBackward(INDArray x, INDArray epsNext, long[] begin, long[] end, long[] stride,
                                          int beginMask, int ellipsisMask, int endMask, int newAxisMask,
                                          int shrinkAxisMask) {
        long[] iArgs = buildIArgs(beginMask, ellipsisMask, endMask, newAxisMask, shrinkAxisMask, begin, end, stride);
        DynamicCustomOp op = DynamicCustomOp.builder("strided_slice_bp")
                .addInputs(x, epsNext)
                .addIntegerArguments(iArgs)
                .build();
        return Nd4j.exec(op)[0];
    }

    // ------------------------------------------------------------------------------------------
    // Deterministic, dtype-aware, bit-pattern-preserving test data.
    // ------------------------------------------------------------------------------------------

    private static INDArray testData(DataType dtype, long... shape) {
        long length = 1;
        for (long s : shape) length *= s;
        int len = Math.toIntExact(length);
        switch (dtype) {
            case BOOL: {
                boolean[] vals = new boolean[len];
                for (int i = 0; i < len; i++) vals[i] = (i % 3) != 0;
                return Nd4j.createFromArray(vals).reshape(shape);
            }
            case INT: {
                int[] pattern = {0, 1, -1, Integer.MAX_VALUE, Integer.MIN_VALUE, 42, -42, 7, -7, 1000};
                int[] vals = new int[len];
                for (int i = 0; i < len; i++) vals[i] = pattern[i % pattern.length];
                return Nd4j.createFromArray(vals).reshape(shape);
            }
            case LONG: {
                long[] pattern = {0L, 1L, -1L, Long.MAX_VALUE, Long.MIN_VALUE, 42L, -42L, 7L, -7L, 1000L};
                long[] vals = new long[len];
                for (int i = 0; i < len; i++) vals[i] = pattern[i % pattern.length];
                return Nd4j.createFromArray(vals).reshape(shape);
            }
            default: {
                // DOUBLE / FLOAT / HALF: include signed zero, a quiet NaN with a custom payload,
                // both infinities, and sub-normal/precision-edge values.
                double[] pattern = {0.0, -0.0, Double.longBitsToDouble(0x7ff8000000000123L),
                        Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.MIN_VALUE,
                        -Double.MIN_VALUE, 1.0000000000000002, -3.25, 0.333251953125};
                double[] vals = new double[len];
                for (int i = 0; i < len; i++) vals[i] = pattern[i % pattern.length];
                return Nd4j.createFromArray(vals).castTo(dtype).reshape(shape);
            }
        }
    }

    private static void assertRawBitEqual(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        if (expected.length() == 0) return;
        try (INDArray e = expected.dup('c'); INDArray a = actual.dup('c')) {
            ByteBuffer eb = e.data().asNio();
            ByteBuffer ab = a.data().asNio();
            int bytes = Math.toIntExact(e.length() * e.dataType().width());
            for (int i = 0; i < bytes; ++i)
                assertEquals(eb.get(i), ab.get(i), context + ": raw storage byte " + i);
        }
    }

    // ------------------------------------------------------------------------------------------
    // Tests
    // ------------------------------------------------------------------------------------------

    @Test
    void exactReproIsFixed() {
        Case c = coreCases().get(0);
        INDArray input = testData(DataType.DOUBLE, c.inputShape);

        INDArray expected = oracleForward(input, c.begin, c.end, c.stride, c.beginMask, c.ellipsisMask,
                c.endMask, c.newAxisMask, c.shrinkAxisMask);
        assertArrayEquals(new long[]{4, 3}, expected.shape(),
                "oracle sanity check: exact repro must NOT collapse to [1,1]");

        INDArray actual = execForward(input, c.begin, c.end, c.stride, c.beginMask, c.ellipsisMask,
                c.endMask, c.newAxisMask, c.shrinkAxisMask);
        assertRawBitEqual(expected, actual, c.description);
    }

    @ParameterizedTest(name = "{0} [{1}]")
    @MethodSource("forwardCases")
    void forwardMatchesOracle(Case c, DataType dtype) {
        INDArray input = testData(dtype, c.inputShape);
        INDArray expected = oracleForward(input, c.begin, c.end, c.stride, c.beginMask, c.ellipsisMask,
                c.endMask, c.newAxisMask, c.shrinkAxisMask);
        INDArray actual = execForward(input, c.begin, c.end, c.stride, c.beginMask, c.ellipsisMask,
                c.endMask, c.newAxisMask, c.shrinkAxisMask);
        assertRawBitEqual(expected, actual, c.description + " [" + dtype + "]");
    }

    @ParameterizedTest(name = "{0} [{1}]")
    @MethodSource("bpCases")
    void backwardScatterMatchesOracle(Case c, DataType dtype) {
        INDArray x = testData(dtype, c.inputShape);
        Dense d = resolveDense(c.inputShape, c.begin, c.end, c.stride, c.beginMask, c.ellipsisMask,
                c.endMask, c.newAxisMask, c.shrinkAxisMask);
        INDArray epsNext = testData(dtype, d.outputShape);

        INDArray expected = oracleScatter(c.inputShape, dtype, epsNext, c.begin, c.end, c.stride,
                c.beginMask, c.ellipsisMask, c.endMask, c.newAxisMask, c.shrinkAxisMask);
        INDArray actual = execBackward(x, epsNext, c.begin, c.end, c.stride, c.beginMask, c.ellipsisMask,
                c.endMask, c.newAxisMask, c.shrinkAxisMask);
        assertRawBitEqual(expected, actual, "BP " + c.description + " [" + dtype + "]");
    }

    @ParameterizedTest(name = "{0} [{1}]")
    @MethodSource("structuralCases")
    void structuralCasesMatchOracle(String name, DataType dtype) {
        switch (name) {
            case "new_axis combined with negative stride": {
                // input [4,6]; sparse spec: d=0 new_axis, d=1 real axis -> input axis 0
                // (begin=3,end=0,stride=-1 => indices {3,2,1}), implicit trailing ellipsis covers
                // input axis 1 in full.
                long[] inputShape = {4, 6};
                long[] begin = {0, 3};
                long[] end = {0, 0};
                long[] stride = {0, -1};
                int newAxisMask = 0b1;
                INDArray input = testData(dtype, inputShape);
                INDArray expected = oracleForward(input, begin, end, stride, 0, 0, 0, newAxisMask, 0);
                assertArrayEquals(new long[]{1, 3, 6}, expected.shape());
                INDArray actual = execForward(input, begin, end, stride, 0, 0, 0, newAxisMask, 0);
                assertRawBitEqual(expected, actual, name + " [" + dtype + "]");
                break;
            }
            case "F-order input (dup('f'))": {
                long[] inputShape = {3, 4};
                long[] begin = {2, 0};
                long[] end = {0, 4};
                long[] stride = {-1, 1};
                INDArray input = testData(dtype, inputShape).dup('f');
                INDArray expected = oracleForward(input, begin, end, stride, 0, 0, 0, 0, 0);
                INDArray actual = execForward(input, begin, end, stride, 0, 0, 0, 0, 0);
                assertRawBitEqual(expected, actual, name + " [" + dtype + "]");
                break;
            }
            case "offset/stepped view input": {
                long[] baseShape = {6, 8};
                INDArray base = testData(dtype, baseShape);
                // Offset (rows 1..4) + non-unit stride (every other column): a view with a
                // non-default buffer offset AND non-default strides, built via plain positive
                // indexing (independent of strided_slice).
                INDArray view = base.get(NDArrayIndex.interval(1, 1, 5, false), NDArrayIndex.interval(0, 2, 8, false));
                long[] begin = {3, 0};
                long[] end = {0, view.size(1)};
                long[] stride = {-1, 1};
                INDArray expected = oracleForward(view, begin, end, stride, 0, 0, 0, 0, 0);
                INDArray actual = execForward(view, begin, end, stride, 0, 0, 0, 0, 0);
                assertRawBitEqual(expected, actual, name + " [" + dtype + "]");
                break;
            }
            case "ellipsis expands the trailing axis": {
                // input [3,4,5]; sparse spec: d=0 real axis -> input axis 0 (negative stride),
                // d=1 explicit ellipsis -> expands to cover input axes 1 and 2 in full.
                long[] inputShape = {3, 4, 5};
                long[] begin = {2, 0};
                long[] end = {0, 0};
                long[] stride = {-1, 0};
                int ellipsisMask = 0b10;
                INDArray input = testData(dtype, inputShape);
                INDArray expected = oracleForward(input, begin, end, stride, 0, ellipsisMask, 0, 0, 0);
                // axis 0: begin=2, end=0, stride=-1 -> indices {2,1}, size 2 (NOT the full
                // dimension - end=0 here is an explicit exclusive bound, not end_mask).
                assertArrayEquals(new long[]{2, 4, 5}, expected.shape());
                INDArray actual = execForward(input, begin, end, stride, 0, ellipsisMask, 0, 0, 0);
                assertRawBitEqual(expected, actual, name + " [" + dtype + "]");
                break;
            }
            default:
                throw new IllegalArgumentException("Unknown structural case: " + name);
        }
    }
}
