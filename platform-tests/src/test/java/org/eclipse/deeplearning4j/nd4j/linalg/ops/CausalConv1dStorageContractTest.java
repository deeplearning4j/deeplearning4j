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
import org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1dWithPrefix;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRuleWithPrefix;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * The storage contract of causal_conv1d / causal_conv1d_with_prefix (helpers/{cpu,cuda}/causal_conv1d.*) and the
 * stateIn / stateOut part of gated_delta_rule_with_prefix, decided on the bytes each view addresses
 * (array/ArrayByteOverlap.h, ADR-0141):
 * <ul>
 *   <li>stateOut may BE stateIn (in-place history reuse): the result equals the call with separate arrays, with or
 *       without a prefix output, on every backend;</li>
 *   <li>prefixOut is written through its own strides, so a stepped view of a wider checkpoint buffer holds exactly the
 *       dense result and its gaps are untouched;</li>
 *   <li>two views of one buffer that share no byte (an interleaved stateIn / stateOut pair) are independent;</li>
 *   <li>any other stateIn / stateOut sharing is refused, with or without a prefix output.</li>
 * </ul>
 * Every comparison is exact: the aliased and the separate calls run the same arithmetic in the same order.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class CausalConv1dStorageContractTest extends BaseNd4jTestWithBackends {

    private static final int B = 2;
    private static final int D = 64;
    /** Convolution width; the carried history is K - 1 = 3 steps. */
    private static final int K = 4;
    /** Repeats of the aliased call: a cross-thread read-after-write race shows on some of them. */
    private static final int RACE_REPEATS = 8;

    private static INDArray input(int l) {
        return Nd4j.linspace(1, B * l * D, B * l * D, DataType.FLOAT).reshape(B, l, D).muli(0.01f);
    }

    private static INDArray weight() {
        return Nd4j.linspace(1, D * K, D * K, DataType.FLOAT).reshape(D, K).muli(0.001f);
    }

    private static INDArray bias() {
        return Nd4j.linspace(1, D, D, DataType.FLOAT).muli(0.1f);
    }

    /** Distinct history values, so a slot read from the wrong step or position is visible. */
    private static void fillHistory(INDArray state) {
        float value = 0.25f;
        for (int b = 0; b < B; b++) {
            for (int d = 0; d < D; d++) {
                for (int kk = 0; kk < K - 1; kk++) {
                    state.putScalar(new long[]{b, d, kk}, value);
                    value = value * -1.25f + 0.0625f;
                    if (Math.abs(value) > 8.0f) {
                        value = 0.125f * (kk + 1);
                    }
                }
            }
        }
    }

    private static INDArray history() {
        INDArray state = Nd4j.create(DataType.FLOAT, B, D, K - 1);
        fillHistory(state);
        return state;
    }

    private static void exec(DynamicCustomOp op) {
        Nd4j.getExecutioner().exec(op);
        Nd4j.getExecutioner().commit();
    }

    private static void assertExact(INDArray expected, INDArray actual, String what) {
        assertEquals(0.0, expected.sub(actual).amaxNumber().doubleValue(), 0.0, what);
    }

    /** {@code view} and {@code base} are one storage, {@code view}'s element 0 at {@code base}'s flat index. */
    private static void assertSharesStorage(INDArray view, INDArray base, long baseIndex) {
        float saved = base.getFloat(baseIndex);
        view.putScalar(new long[view.rank()], 1234.5f);
        assertEquals(1234.5f, base.getFloat(baseIndex), 0.0f, "the view is not a view of the base buffer");
        base.putScalar(baseIndex, saved);
    }

    private static INDArray[] separateCall(INDArray x, INDArray w, INDArray bias, INDArray stateIn, int l) {
        INDArray output = Nd4j.create(DataType.FLOAT, B, l, D);
        INDArray stateOut = Nd4j.create(DataType.FLOAT, B, D, K - 1);
        CausalConv1d op = new CausalConv1d(x, w, bias, stateIn.dup(), 0);
        op.addOutputArgument(output, stateOut);
        exec(op);
        return new INDArray[]{output, stateOut};
    }

    private static INDArray[] separatePrefixCall(INDArray x, INDArray w, INDArray bias, INDArray stateIn, int l) {
        INDArray output = Nd4j.create(DataType.FLOAT, B, l, D);
        INDArray stateOut = Nd4j.create(DataType.FLOAT, B, D, K - 1);
        INDArray prefix = Nd4j.create(DataType.FLOAT, l, B, D, K - 1);
        CausalConv1dWithPrefix op = new CausalConv1dWithPrefix(x, w, bias, stateIn.dup(),
                Nd4j.scalar(DataType.INT64, (long) l));
        op.addOutputArgument(output, stateOut, prefix);
        exec(op);
        return new INDArray[]{output, stateOut, prefix};
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void inPlaceStateMatchesSeparateState(Nd4jBackend backend) {
        // L < K - 1: the new history keeps K - 1 - L steps of the old one, so slot kk reads old slot kk + L, which is
        // slot kk + L's own write target when stateOut IS stateIn.
        for (int l : new int[]{1, 2, 5}) {
            INDArray x = input(l);
            INDArray w = weight();
            INDArray bias = bias();
            INDArray[] expected = separateCall(x, w, bias, history(), l);
            for (int repeat = 0; repeat < RACE_REPEATS; repeat++) {
                INDArray state = history();
                INDArray output = Nd4j.create(DataType.FLOAT, B, l, D);
                CausalConv1d op = new CausalConv1d(x, w, bias, state, 0);
                op.addOutputArgument(output, state);
                exec(op);
                assertExact(expected[0], output, "L=" + l + " repeat " + repeat + ": output with stateOut == stateIn");
                assertExact(expected[1], state, "L=" + l + " repeat " + repeat + ": in-place history");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void prefixWithInPlaceStateMatchesSeparate(Nd4jBackend backend) {
        // Prefix slots m < K - 1 read the incoming history: they must see it as loaded, not as the update left it.
        for (int l : new int[]{1, 2, 5}) {
            INDArray x = input(l);
            INDArray w = weight();
            INDArray bias = bias();
            INDArray[] expected = separatePrefixCall(x, w, bias, history(), l);
            for (int repeat = 0; repeat < RACE_REPEATS; repeat++) {
                INDArray state = history();
                INDArray output = Nd4j.create(DataType.FLOAT, B, l, D);
                INDArray prefix = Nd4j.create(DataType.FLOAT, l, B, D, K - 1);
                CausalConv1dWithPrefix op = new CausalConv1dWithPrefix(x, w, bias, state,
                        Nd4j.scalar(DataType.INT64, (long) l));
                op.addOutputArgument(output, state, prefix);
                exec(op);
                String at = "L=" + l + " repeat " + repeat + ": ";
                assertExact(expected[0], output, at + "output with stateOut == stateIn");
                assertExact(expected[1], state, at + "in-place history");
                assertExact(expected[2], prefix, at + "prefix checkpoints with stateOut == stateIn");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void steppedPrefixViewIsWrittenThroughItsStrides(Nd4jBackend backend) {
        int l = 5;
        INDArray x = input(l);
        INDArray w = weight();
        INDArray bias = bias();
        INDArray[] expected = separatePrefixCall(x, w, bias, history(), l);

        // Every other history column of a wider checkpoint buffer: the view's last stride is 2.
        INDArray wide = Nd4j.zeros(DataType.FLOAT, l, B, D, 2 * (K - 1));
        INDArray prefix = wide.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                NDArrayIndex.interval(0, 2, 2 * (K - 1)));
        INDArray gaps = wide.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                NDArrayIndex.interval(1, 2, 2 * (K - 1)));
        assertEquals(2L, prefix.stride(3), "the prefix view must be stepped");
        assertSharesStorage(prefix, wide, 0);

        INDArray output = Nd4j.create(DataType.FLOAT, B, l, D);
        INDArray stateOut = Nd4j.create(DataType.FLOAT, B, D, K - 1);
        CausalConv1dWithPrefix op = new CausalConv1dWithPrefix(x, w, bias, history(),
                Nd4j.scalar(DataType.INT64, (long) l));
        op.addOutputArgument(output, stateOut, prefix);
        exec(op);

        assertExact(expected[2], prefix, "stepped prefix view");
        assertEquals(0.0, gaps.amaxNumber().doubleValue(), 0.0, "the prefix view's gaps were written");
        assertExact(expected[0], output, "output beside a stepped prefix view");
        assertExact(expected[1], stateOut, "history beside a stepped prefix view");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void interleavedStateViewsAreIndependent(Nd4jBackend backend) {
        for (boolean withPrefix : new boolean[]{false, true}) {
            int l = 2;
            INDArray x = input(l);
            INDArray w = weight();
            INDArray bias = bias();
            INDArray incoming = history();

            // stateIn on the even columns, stateOut on the odd columns of one buffer: no byte is shared.
            INDArray buffer = Nd4j.zeros(DataType.FLOAT, B, D, 2 * (K - 1));
            INDArray stateIn = buffer.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * (K - 1)));
            INDArray stateOut = buffer.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(1, 2, 2 * (K - 1)));
            assertSharesStorage(stateOut, buffer, 1);
            stateIn.assign(incoming);

            INDArray output = Nd4j.create(DataType.FLOAT, B, l, D);
            String at = withPrefix ? "with prefix: " : "without prefix: ";
            if (withPrefix) {
                INDArray[] expected = separatePrefixCall(x, w, bias, incoming, l);
                INDArray prefix = Nd4j.create(DataType.FLOAT, l, B, D, K - 1);
                CausalConv1dWithPrefix op = new CausalConv1dWithPrefix(x, w, bias, stateIn,
                        Nd4j.scalar(DataType.INT64, (long) l));
                op.addOutputArgument(output, stateOut, prefix);
                exec(op);
                assertExact(expected[0], output, at + "output");
                assertExact(expected[1], stateOut, at + "history in the odd columns");
                assertExact(expected[2], prefix, at + "prefix checkpoints");
            } else {
                INDArray[] expected = separateCall(x, w, bias, incoming, l);
                CausalConv1d op = new CausalConv1d(x, w, bias, stateIn, 0);
                op.addOutputArgument(output, stateOut);
                exec(op);
                assertExact(expected[0], output, at + "output");
                assertExact(expected[1], stateOut, at + "history in the odd columns");
            }
            assertExact(incoming, stateIn, at + "stateIn (the even columns) was written");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void partiallyOverlappingStatesAreRefused(Nd4jBackend backend) {
        int l = 2;
        long n = (long) B * D * (K - 1);
        INDArray x = input(l);
        INDArray w = weight();
        INDArray bias = bias();
        for (boolean withPrefix : new boolean[]{false, true}) {
            String at = withPrefix ? "with prefix: " : "without prefix: ";
            // The same call on two disjoint dense windows of one buffer runs, so the refusal below is the overlap's.
            INDArray disjoint = Nd4j.zeros(DataType.FLOAT, 2 * n);
            INDArray disjointIn = disjoint.get(NDArrayIndex.interval(0, n)).reshape('c', B, D, K - 1);
            INDArray disjointOut = disjoint.get(NDArrayIndex.interval(n, 2 * n)).reshape('c', B, D, K - 1);
            assertSharesStorage(disjointOut, disjoint, n);
            fillHistory(disjointIn);
            exec(causalCall(x, w, bias, disjointIn, disjointOut, l, withPrefix));
            INDArray[] expected = withPrefix ? separatePrefixCall(x, w, bias, history(), l) : separateCall(x, w, bias, history(), l);
            assertExact(expected[1], disjointOut, at + "disjoint windows of one buffer");

            // stateOut one element after stateIn: every byte but one is shared, at a different position.
            INDArray shifted = Nd4j.zeros(DataType.FLOAT, n + 1);
            INDArray stateIn = shifted.get(NDArrayIndex.interval(0, n)).reshape('c', B, D, K - 1);
            INDArray stateOut = shifted.get(NDArrayIndex.interval(1, n + 1)).reshape('c', B, D, K - 1);
            assertSharesStorage(stateOut, shifted, 1);
            fillHistory(stateIn);
            DynamicCustomOp overlapping = causalCall(x, w, bias, stateIn, stateOut, l, withPrefix);
            assertThrows(RuntimeException.class, () -> exec(overlapping), at + "stateOut partially overlapping stateIn ran");
        }
    }

    private static DynamicCustomOp causalCall(INDArray x, INDArray w, INDArray bias, INDArray stateIn, INDArray stateOut,
                                              int l, boolean withPrefix) {
        INDArray output = Nd4j.create(DataType.FLOAT, B, l, D);
        if (!withPrefix) {
            CausalConv1d op = new CausalConv1d(x, w, bias, stateIn, 0);
            op.addOutputArgument(output, stateOut);
            return op;
        }
        CausalConv1dWithPrefix op = new CausalConv1dWithPrefix(x, w, bias, stateIn, Nd4j.scalar(DataType.INT64, (long) l));
        op.addOutputArgument(output, stateOut, Nd4j.create(DataType.FLOAT, l, B, D, K - 1));
        return op;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gatedDeltaRuleWithPrefixRefusesPartiallyOverlappingStates(Nd4jBackend backend) {
        int batch = 1, l = 2, heads = 1, dk = 2, dv = 2;
        long n = (long) batch * heads * dk * dv;
        INDArray q = Nd4j.linspace(1, batch * l * heads * dk, batch * l * heads * dk, DataType.FLOAT)
                .reshape(batch, l, heads, dk).muli(0.1f);
        INDArray k = q.mul(0.5f);
        INDArray v = Nd4j.linspace(1, batch * l * heads * dv, batch * l * heads * dv, DataType.FLOAT)
                .reshape(batch, l, heads, dv).muli(0.2f);
        INDArray beta = Nd4j.zeros(DataType.FLOAT, batch, l, heads).addi(0.5f);
        INDArray gate = Nd4j.zeros(DataType.FLOAT, batch, l, heads).subi(0.1f);

        // Disjoint dense windows of one buffer: the call runs.
        INDArray disjoint = Nd4j.zeros(DataType.FLOAT, 2 * n);
        INDArray disjointIn = disjoint.get(NDArrayIndex.interval(0, n)).reshape('c', batch, heads, dk, dv);
        INDArray disjointOut = disjoint.get(NDArrayIndex.interval(n, 2 * n)).reshape('c', batch, heads, dk, dv);
        assertSharesStorage(disjointOut, disjoint, n);
        disjointIn.assign(0.25f);
        exec(gdrCall(q, k, v, beta, gate, disjointIn, disjointOut, batch, l, heads, dk, dv));

        // stateOut one element after stateIn.
        INDArray shifted = Nd4j.zeros(DataType.FLOAT, n + 1);
        INDArray stateIn = shifted.get(NDArrayIndex.interval(0, n)).reshape('c', batch, heads, dk, dv);
        INDArray stateOut = shifted.get(NDArrayIndex.interval(1, n + 1)).reshape('c', batch, heads, dk, dv);
        assertSharesStorage(stateOut, shifted, 1);
        stateIn.assign(0.25f);
        DynamicCustomOp overlapping = gdrCall(q, k, v, beta, gate, stateIn, stateOut, batch, l, heads, dk, dv);
        assertThrows(RuntimeException.class, () -> exec(overlapping),
                "gated_delta_rule_with_prefix ran with stateOut partially overlapping stateIn");
    }

    private static DynamicCustomOp gdrCall(INDArray q, INDArray k, INDArray v, INDArray beta, INDArray gate,
                                           INDArray stateIn, INDArray stateOut, int batch, int l, int heads, int dk, int dv) {
        GatedDeltaRuleWithPrefix op = new GatedDeltaRuleWithPrefix(q, k, v, beta, gate, stateIn,
                Nd4j.scalar(DataType.INT64, (long) l));
        op.addOutputArgument(Nd4j.create(DataType.FLOAT, batch, l, heads, dv), stateOut,
                Nd4j.create(DataType.FLOAT, l, batch, heads, dk, dv));
        return op;
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
