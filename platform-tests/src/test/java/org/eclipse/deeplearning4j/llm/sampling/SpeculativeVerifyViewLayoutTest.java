/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.llm.sampling;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ProbabilityRowSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SpeculativeVerify;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * speculative_verify and probability_row_sample on operands of every layout. The CPU and CUDA helpers address each
 * operand through its own shape and strides (speculative_decoding.h speculativeElementOffset), so a strided, F-order,
 * offset or permuted view of any input, and a strided or offset view of either output, must give exactly the result
 * of the dense C call. Before, the helpers read raw dense offsets and gated only the ordering flag: a stepped or
 * offset C view was misread and an F-order one rejected.
 *
 * <p>Each layout is asserted to really be that layout before it runs. Every case names the backend whose helper it
 * runs; it is skipped only outside that backend's own batch.</p>
 */
public class SpeculativeVerifyViewLayoutTest {
    private static final int K = 3;
    private static final int V = 7;
    private static final int ROWS = 4;
    private static final long ROW_BASE = SpeculativeVerify.DEFAULT_ROW_BASE;

    private enum Layout { STRIDED, F_ORDER, OFFSET, PERMUTED }

    @ParameterizedTest(name = "target rows of every layout/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void targetRowsOfEveryLayoutVerifyLikeTheDenseRows(String backend) {
        requireBackend(backend);
        INDArray ids = Nd4j.createFromArray(2L, 5L, 0L);
        for (long s = 1; s <= 8; s++) {
            long root = root(s);
            INDArray dense = rows(new long[] {1, K + 1, V}, 20261201L + s);
            INDArray[] expected = verify(dense, null, ids, root);
            for (Layout layout : Layout.values()) {
                INDArray view = viewOf(layout, dense);
                assertLayout(layout, dense, view);
                assertSameResult(expected, verify(view, null, ids, root), layout + " target, root " + root);
            }
        }
    }

    @ParameterizedTest(name = "draft rows of every layout/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void draftRowsOfEveryLayoutVerifyLikeTheDenseRows(String backend) {
        requireBackend(backend);
        INDArray ids = Nd4j.createFromArray(4L, 1L, 6L);
        for (long s = 1; s <= 8; s++) {
            long root = root(100 + s);
            INDArray target = rows(new long[] {1, K + 1, V}, 20261202L + s);
            INDArray dense = rows(new long[] {1, K, V}, 20261203L + s);
            INDArray[] expected = verify(target, dense, ids, root);
            for (Layout layout : Layout.values()) {
                INDArray view = viewOf(layout, dense);
                assertLayout(layout, dense, view);
                assertSameResult(expected, verify(target, view, ids, root), layout + " draft rows, root " + root);
                // Both row operands non-dense at once, in different layouts.
                INDArray targetView = viewOf(layout == Layout.STRIDED ? Layout.OFFSET : Layout.STRIDED, target);
                assertSameResult(expected, verify(targetView, view, ids, root),
                        layout + " draft rows with a non-dense target, root " + root);
            }
        }
    }

    @ParameterizedTest(name = "draft ids of every layout/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void draftIdsOfEveryLayoutVerifyLikeTheDenseIds(String backend) {
        requireBackend(backend);
        INDArray target = rows(new long[] {1, K + 1, V}, 20261204L);
        // With B = 1 the ids hold K elements on one non-unit axis: an F-order or permuted view differs from dense C
        // only on a size-1 axis, so it is dense by construction. The stepped and offset views are the real layouts.
        Layout[] idLayouts = {Layout.STRIDED, Layout.OFFSET};
        for (DataType idType : new DataType[] {DataType.INT64, DataType.INT32, DataType.UINT64, DataType.BYTE}) {
            INDArray dense = Nd4j.createFromArray(3L, 0L, 5L).castTo(idType);
            for (long s = 1; s <= 4; s++) {
                long root = root(200 + s);
                INDArray[] expected = verify(target, null, dense, root);
                for (Layout layout : idLayouts) {
                    INDArray view = viewOf(layout, dense);
                    assertLayout(layout, dense, view);
                    assertSameResult(expected, verify(target, null, view, root), layout + " " + idType + " ids, root " + root);
                }
            }
        }
    }

    @ParameterizedTest(name = "outputs written through non-dense views/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void outputsWrittenThroughNonDenseViewsHoldTheDenseResult(String backend) {
        requireBackend(backend);
        INDArray ids = Nd4j.createFromArray(1L, 6L, 2L);
        for (long s = 1; s <= 8; s++) {
            long root = root(300 + s);
            INDArray target = rows(new long[] {1, K + 1, V}, 20261205L + s);
            INDArray[] expected = verify(target, null, ids, root);

            // Tokens: every other column of [1, 2(K+1)]; accepted: element 1 of [3] (an offset view).
            INDArray tokenBase = Nd4j.valueArrayOf(new long[] {1, 2 * (K + 1)}, 99L, DataType.INT64);
            INDArray tokens = tokenBase.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * (K + 1)));
            INDArray acceptedBase = Nd4j.valueArrayOf(new long[] {3}, 99L, DataType.INT64);
            INDArray accepted = acceptedBase.get(NDArrayIndex.interval(1, 2));
            assertEquals(2L, tokens.stride(1), "the token view is strided");
            assertTrue(accepted.offset() > 0, "the accepted view is offset");

            SpeculativeVerify op = new SpeculativeVerify(target, ids, root, ROW_BASE);
            op.addOutputArgument(tokens, accepted);
            Nd4j.exec(op);
            String what = "root " + root;
            assertArrayEquals(expected[0].data().asLong(), tokens.dup('c').data().asLong(), what + ": tokens");
            assertEquals(expected[1].getLong(0), accepted.getLong(0), what + ": accepted");
            // Nothing outside the views was written.
            long[] tokenAll = tokenBase.dup('c').data().asLong();
            for (int i = 1; i < tokenAll.length; i += 2) assertEquals(99L, tokenAll[i], what + ": token base column " + i);
            assertEquals(99L, acceptedBase.getLong(0), what + ": accepted base element 0");
            assertEquals(99L, acceptedBase.getLong(2), what + ": accepted base element 2");
        }
    }

    @ParameterizedTest(name = "probability_row_sample over every layout/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void probabilityRowSampleOverEveryLayoutDrawsLikeTheDenseRows(String backend) {
        requireBackend(backend);
        for (long s = 1; s <= 8; s++) {
            long root = root(400 + s);
            INDArray dense = rows(new long[] {ROWS, V}, 20261206L + s);
            long[] expected = Nd4j.exec(new ProbabilityRowSample(dense, root, 1L))[0].dup('c').data().asLong();
            for (Layout layout : Layout.values()) {
                INDArray view = viewOf(layout, dense);
                assertLayout(layout, dense, view);
                long[] actual = Nd4j.exec(new ProbabilityRowSample(view, root, 1L))[0].dup('c').data().asLong();
                assertArrayEquals(expected, actual, layout + " probabilities, root " + root);
            }
            // The tokens written through a strided view of [2 * ROWS].
            INDArray tokenBase = Nd4j.valueArrayOf(new long[] {2 * ROWS}, 99L, DataType.INT64);
            INDArray tokens = tokenBase.get(NDArrayIndex.interval(0, 2, 2 * ROWS));
            ProbabilityRowSample op = new ProbabilityRowSample(dense, root, 1L);
            op.addOutputArgument(tokens);
            Nd4j.exec(op);
            assertArrayEquals(expected, tokens.dup('c').data().asLong(), "strided tokens, root " + root);
            long[] all = tokenBase.dup('c').data().asLong();
            for (int i = 1; i < all.length; i += 2) assertEquals(99L, all[i], "token base element " + i);
        }
    }

    // ---------------------------------------------------------------------------------------

    private static long root(long s) {
        return TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(8_675_309L + s), s);
    }

    private static INDArray[] verify(INDArray target, INDArray draftProbs, INDArray ids, long root) {
        INDArray[] out = Nd4j.exec(draftProbs == null ? new SpeculativeVerify(target, ids, root, ROW_BASE)
                : new SpeculativeVerify(target, draftProbs, ids, root, ROW_BASE));
        return new INDArray[] {out[0].dup('c'), out[1].dup('c')};
    }

    private static void assertSameResult(INDArray[] expected, INDArray[] actual, String what) {
        assertArrayEquals(expected[0].data().asLong(), actual[0].data().asLong(), what + ": tokens");
        assertEquals(expected[1].getLong(0), actual[1].getLong(0), what + ": accepted");
    }

    /** Dense C FLOAT rows of {@code shape}, each last-axis row a normalized distribution with some zero mass. */
    private static INDArray rows(long[] shape, long seed) {
        Random random = new Random(seed);
        int vocab = (int) shape[shape.length - 1];
        int count = 1;
        for (long d : shape) count *= (int) d;
        float[] flat = new float[count];
        for (int r = 0; r < count / vocab; r++) {
            float sum = 0.0f;
            for (int v = 0; v < vocab; v++) {
                flat[r * vocab + v] = random.nextInt(4) == 0 ? 0.0f : random.nextFloat() + 0.01f;
                sum += flat[r * vocab + v];
            }
            if (sum == 0.0f) {
                flat[r * vocab] = 1.0f;
                sum = 1.0f;
            }
            for (int v = 0; v < vocab; v++) flat[r * vocab + v] /= sum;
        }
        return Nd4j.create(flat, shape, DataType.FLOAT);
    }

    /** A view of {@code layout} holding exactly {@code dense}'s logical values. */
    private static INDArray viewOf(Layout layout, INDArray dense) {
        long[] shape = dense.shape();
        int rank = shape.length;
        switch (layout) {
            case STRIDED: {
                // Every other element of the last axis of a twice-as-wide base.
                long[] baseShape = shape.clone();
                baseShape[rank - 1] *= 2;
                INDArray base = Nd4j.zeros(dense.dataType(), baseShape);
                INDArrayIndex[] index = allIndices(rank);
                index[rank - 1] = NDArrayIndex.interval(0, 2, baseShape[rank - 1]);
                INDArray view = base.get(index);
                view.assign(dense);
                return view;
            }
            case F_ORDER:
                return dense.dup('f');
            case OFFSET: {
                // Rows 1.. of a base one leading row taller: the view starts past row 0.
                long[] baseShape = shape.clone();
                baseShape[0] += 1;
                INDArray base = Nd4j.zeros(dense.dataType(), baseShape);
                INDArrayIndex[] index = allIndices(rank);
                index[0] = NDArrayIndex.interval(1, baseShape[0]);
                INDArray view = base.get(index);
                view.assign(dense);
                return view;
            }
            case PERMUTED: {
                // The reversed-axes copy, permuted back: the logical values of dense with reversed strides.
                long[] reverse = new long[rank];
                for (int i = 0; i < rank; i++) reverse[i] = rank - 1 - i;
                return dense.permute(reverse).dup('c').permute(reverse);
            }
            default:
                throw new IllegalArgumentException(layout.name());
        }
    }

    /** {@code view} holds {@code dense}'s values and really has {@code layout}. */
    private static void assertLayout(Layout layout, INDArray dense, INDArray view) {
        assertArrayEquals(dense.shape(), view.shape(), layout + ": shape");
        assertArrayEquals(dense.dup('c').castTo(DataType.DOUBLE).data().asDouble(),
                view.dup('c').castTo(DataType.DOUBLE).data().asDouble(), layout + ": values");
        int last = view.rank() - 1;
        switch (layout) {
            case STRIDED:
                assertEquals(2L, view.stride(last), "the strided view steps its last axis by 2");
                break;
            case F_ORDER:
                assertEquals('f', view.ordering(), "the F-order copy is F-ordered");
                if (view.rank() > 1) assertNotEquals(1L, view.stride(last), "F order is not unit-stride on the last axis");
                break;
            case OFFSET:
                assertTrue(view.offset() > 0, "the offset view starts past its base");
                break;
            case PERMUTED:
                assertTrue(view.rank() > 1, "a permutation needs rank 2 or more");
                assertTrue(!Arrays.equals(dense.stride(), view.stride()), "the permuted view has non-C strides: "
                        + Arrays.toString(view.stride()));
                break;
            default:
                throw new IllegalArgumentException(layout.name());
        }
    }

    private static INDArrayIndex[] allIndices(int rank) {
        INDArrayIndex[] index = new INDArrayIndex[rank];
        for (int i = 0; i < rank; i++) index[i] = NDArrayIndex.all();
        return index;
    }

    /** Skips outside {@code backend}'s own batch; inside it the case runs, and the CUDA batch must hold a device. */
    private static void requireBackend(String backend) {
        String here = Nd4j.getBackend().getBackendId();
        assumeTrue(backend.equals(here),
                "the " + backend + " case runs in the nd4j-" + backend + " batch; this batch is " + here);
        if ("cuda".equals(backend))
            assertTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 0, "the nd4j-cuda batch has no CUDA device");
    }
}
