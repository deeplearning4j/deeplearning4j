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
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.OpValidation;
import org.nd4j.autodiff.validation.TestCase;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.custom.BatchMmul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@code batched_gemm} against a DOUBLE reference: {@code C_e = alpha_e * op(A_e) op(B_e)} for every batch
 * entry {@code e}, where alpha and beta are each empty (1 and 0), one value shared by every entry, or one
 * value per entry.
 *
 * <p>The op has no C input: every output is a pure output that starts as an implicit zero C (batched_gemm.cpp
 * nullifies each output before the GEMM), so beta only ever scales that zero and the output's prior content
 * never contributes, whatever beta is.</p>
 *
 * <p>Every operand holds small integers and alpha/beta are multiples of one half, so every product, sum
 * and result is exact in each matrix dtype (HALF and BFLOAT16 accumulate in FLOAT): the comparison is
 * exact. Covered: FLOAT/DOUBLE/HALF/BFLOAT16; every transpose pair; C-order, F-order and offset, stepped
 * view operands and outputs (a view output must leave the rest of its parent untouched); the prior output
 * is never read (a NaN prior output must not leak, for a zero or a nonzero beta) and alpha == 0 gives zero;
 * rejection of alpha/beta lengths other than one or the batch size; SameDiff gradients of A, B and alpha.</p>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class TestBatchedGemmValidation extends BaseOpValidation {

    private static final int BS = 3;
    private static final int M = 3;
    private static final int K = 5;
    private static final int N = 4;
    private static final double SENTINEL = 7.0;
    private static final boolean[] BOOLS = {false, true};

    private enum Layout { C, F, VIEW }

    public static Stream<Arguments> dtypeConfigs() {
        return BaseNd4jTestWithBackends.configs().flatMap(backend ->
                Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16)
                        .map(dataType -> Arguments.of(backend.get()[0], dataType)));
    }

    /** DOUBLE integers in [-2, 2], different for every seed. */
    private static INDArray integers(long rows, long cols, int seed) {
        double[][] values = new double[(int) rows][(int) cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                values[r][c] = ((r * 7 + c * 3 + seed * 2 + r * c * seed) % 5) - 2;
            }
        }
        return Nd4j.createFromArray(values);
    }

    /** Rows [1, rows] and every other column of a [rows + 1, 2 * cols] parent. */
    private static INDArrayIndex[] viewIndex(long rows, long cols) {
        return new INDArrayIndex[]{NDArrayIndex.interval(1, rows + 1), NDArrayIndex.interval(0, 2, 2 * cols)};
    }

    /** {@code values} in {@code dataType}, laid out as {@code layout}; a view's parent holds the sentinel. */
    private static INDArray place(INDArray values, DataType dataType, Layout layout, INDArray[] parentOut) {
        INDArray typed = values.castTo(dataType);
        if (layout == Layout.C) return typed.dup('c');
        if (layout == Layout.F) return typed.dup('f');
        INDArray parent = Nd4j.create(dataType, values.size(0) + 1, 2 * values.size(1)).assign(SENTINEL);
        INDArray view = parent.get(viewIndex(values.size(0), values.size(1)));
        view.assign(typed);
        if (parentOut != null) parentOut[0] = parent;
        return view;
    }

    /** The op's contract: a pure output, never its prior content (which may hold anything, NaN included). */
    private static INDArray reference(INDArray a, INDArray b, boolean transA, boolean transB, double alpha) {
        return (transA ? a.transpose() : a).mmul(transB ? b.transpose() : b).muli(alpha);
    }

    private static void exec(INDArray alpha, INDArray beta, INDArray[] as, INDArray[] bs, INDArray[] cs,
                             boolean transA, boolean transB) {
        BatchMmul op = new BatchMmul(alpha, beta, as, bs, transA, transB);
        op.addOutputArgument(cs);
        Nd4j.exec(op);
    }

    /** The first element that differs exactly, or -1. */
    private static int firstMismatch(INDArray expected, INDArray actual) {
        double[] exp = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] act = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        for (int i = 0; i < exp.length; i++) {
            if (!(exp[i] == act[i])) return i;
        }
        return -1;
    }

    /**
     * Runs one batch and records every way it differs from the reference. {@code nanPrior} fills every output
     * with NaN first: the op never reads it, whatever {@code beta} holds.
     */
    private static void check(List<String> failed, String name, DataType dataType, boolean transA, boolean transB,
                              Layout operandLayout, Layout outputLayout, INDArray alpha, double[] alphas,
                              INDArray beta, boolean nanPrior) {
        INDArray[] aSrc = new INDArray[BS];
        INDArray[] bSrc = new INDArray[BS];
        INDArray[] cSrc = new INDArray[BS];
        INDArray[] as = new INDArray[BS];
        INDArray[] bs = new INDArray[BS];
        INDArray[] cs = new INDArray[BS];
        INDArray[][] parents = new INDArray[BS][1];
        for (int e = 0; e < BS; e++) {
            aSrc[e] = transA ? integers(K, M, e) : integers(M, K, e);
            bSrc[e] = transB ? integers(N, K, e + BS) : integers(K, N, e + BS);
            cSrc[e] = nanPrior ? Nd4j.valueArrayOf(new long[]{M, N}, Double.NaN, DataType.DOUBLE)
                    : integers(M, N, e + 2 * BS);
            as[e] = place(aSrc[e], dataType, operandLayout, null);
            bs[e] = place(bSrc[e], dataType, operandLayout, null);
            cs[e] = place(cSrc[e], dataType, outputLayout, parents[e]);
        }

        try {
            exec(alpha, beta, as, bs, cs, transA, transB);
        } catch (RuntimeException ex) {
            failed.add(name + ": threw " + ex);
            return;
        }

        for (int e = 0; e < BS; e++) {
            INDArray expected = reference(aSrc[e], bSrc[e], transA, transB, alphas[e]);
            int at = firstMismatch(expected, cs[e]);
            if (at >= 0) {
                failed.add(name + ", entry " + e + ": first mismatch at flat index " + at + ", expected\n"
                        + expected + "\nbut got\n" + cs[e].castTo(DataType.DOUBLE));
            }
            if (parents[e][0] != null) {
                INDArray outside = parents[e][0].castTo(DataType.DOUBLE).dup('c');
                outside.get(viewIndex(M, N)).assign(SENTINEL);
                for (double v : outside.data().asDouble()) {
                    if (v != SENTINEL) {
                        failed.add(name + ", entry " + e + ": wrote outside its view output:\n" + outside);
                        break;
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("dtypeConfigs")
    public void testForwardMatchesReference(Nd4jBackend backend, DataType dataType) {
        // empty alpha/beta mean 1 and 0; a shared value is in the matrix dtype; per-entry values are DOUBLE
        // whatever the matrix dtype, and give entry 1 a zero beta. Beta scales only the implicit zero C, so
        // the expected output is alpha * product for every beta.
        double[] ones = {1, 1, 1};
        double sharedAlpha = 1.5;
        double sharedBeta = 0.5;
        double[] perEntryAlpha = {0.5, 2.0, -1.0};
        double[] perEntryBeta = {0.5, 0.0, -1.5};

        List<String> failed = new ArrayList<>();
        for (boolean transA : BOOLS) {
            for (boolean transB : BOOLS) {
                for (Layout operandLayout : Layout.values()) {
                    for (Layout outputLayout : Layout.values()) {
                        String name = dataType + " tA=" + transA + " tB=" + transB + " operands=" + operandLayout
                                + " output=" + outputLayout;
                        check(failed, name + " alpha/beta=empty", dataType, transA, transB, operandLayout,
                                outputLayout, Nd4j.empty(dataType), ones, Nd4j.empty(dataType), false);
                        check(failed, name + " alpha/beta=shared", dataType, transA, transB, operandLayout,
                                outputLayout, Nd4j.scalar(dataType, sharedAlpha),
                                new double[]{sharedAlpha, sharedAlpha, sharedAlpha},
                                Nd4j.scalar(dataType, sharedBeta), false);
                        check(failed, name + " alpha/beta=per-entry", dataType, transA, transB, operandLayout,
                                outputLayout, Nd4j.createFromArray(perEntryAlpha), perEntryAlpha,
                                Nd4j.createFromArray(perEntryBeta), false);
                    }
                }
            }
        }
        assertTrue(failed.isEmpty(), failed.size() + " failures:\n" + String.join("\n", failed));
    }

    @ParameterizedTest
    @MethodSource("dtypeConfigs")
    public void testPriorOutputIsNeverRead(Nd4jBackend backend, DataType dataType) {
        double[] sharedAlpha = {1.5, 1.5, 1.5};
        double[] perEntryAlpha = {0.5, 2.0, -1.0};
        double[] zeros = {0, 0, 0};
        double[] perEntryBeta = {0.5, 0.0, -1.5};

        List<String> failed = new ArrayList<>();
        for (boolean transA : BOOLS) {
            for (boolean transB : BOOLS) {
                for (Layout outputLayout : Layout.values()) {
                    String name = dataType + " NaN prior output, tA=" + transA + " tB=" + transB
                            + " output=" + outputLayout;
                    check(failed, name + " beta=0 shared", dataType, transA, transB, Layout.C, outputLayout,
                            Nd4j.scalar(dataType, sharedAlpha[0]), sharedAlpha, Nd4j.scalar(dataType, 0.0), true);
                    check(failed, name + " beta=0 per entry", dataType, transA, transB, Layout.F, outputLayout,
                            Nd4j.createFromArray(perEntryAlpha), perEntryAlpha, Nd4j.createFromArray(zeros), true);
                    check(failed, name + " beta empty", dataType, transA, transB, Layout.C, outputLayout,
                            Nd4j.scalar(dataType, sharedAlpha[0]), sharedAlpha, Nd4j.empty(dataType), true);
                    check(failed, name + " beta nonzero shared", dataType, transA, transB, Layout.C, outputLayout,
                            Nd4j.scalar(dataType, sharedAlpha[0]), sharedAlpha, Nd4j.scalar(dataType, 0.5), true);
                    check(failed, name + " beta nonzero per entry", dataType, transA, transB, Layout.F,
                            outputLayout, Nd4j.createFromArray(perEntryAlpha), perEntryAlpha,
                            Nd4j.createFromArray(perEntryBeta), true);
                }
            }
        }
        assertTrue(failed.isEmpty(), failed.size() + " failures:\n" + String.join("\n", failed));
    }

    @ParameterizedTest
    @MethodSource("dtypeConfigs")
    public void testAlphaZeroGivesZeroOutput(Nd4jBackend backend, DataType dataType) {
        // alpha == 0 leaves only beta times the implicit zero C: an entry with alpha 0 is all zeros
        double[] zeros = {0, 0, 0};
        double sharedBeta = 0.5;
        double[] mixedAlpha = {0.0, 2.0, 0.0};
        double[] mixedBeta = {0.5, 0.0, -1.5};

        List<String> failed = new ArrayList<>();
        for (boolean transA : BOOLS) {
            for (boolean transB : BOOLS) {
                for (Layout outputLayout : Layout.values()) {
                    String name = dataType + " tA=" + transA + " tB=" + transB + " output=" + outputLayout;
                    check(failed, name + " alpha=0 shared", dataType, transA, transB, Layout.C, outputLayout,
                            Nd4j.scalar(dataType, 0.0), zeros, Nd4j.scalar(dataType, sharedBeta), false);
                    check(failed, name + " alpha=0 for some entries", dataType, transA, transB, Layout.F,
                            outputLayout, Nd4j.createFromArray(mixedAlpha), mixedAlpha,
                            Nd4j.createFromArray(mixedBeta), false);
                }
            }
        }
        assertTrue(failed.isEmpty(), failed.size() + " failures:\n" + String.join("\n", failed));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAlphaBetaLengthMustBeOneOrBatchSize(Nd4jBackend backend) {
        INDArray[] as = new INDArray[BS];
        INDArray[] bs = new INDArray[BS];
        INDArray[] cs = new INDArray[BS];
        for (int e = 0; e < BS; e++) {
            as[e] = integers(M, K, e).castTo(DataType.FLOAT);
            bs[e] = integers(K, N, e + BS).castTo(DataType.FLOAT);
            cs[e] = Nd4j.create(DataType.FLOAT, new long[]{M, N}, 'f');
        }
        INDArray one = Nd4j.scalar(DataType.FLOAT, 1.0);
        INDArray zero = Nd4j.scalar(DataType.FLOAT, 0.0);

        // two values for three entries
        assertThrows(RuntimeException.class,
                () -> exec(Nd4j.createFromArray(1.0f, 2.0f), zero, as, bs, cs, false, false));
        assertThrows(RuntimeException.class,
                () -> exec(one, Nd4j.createFromArray(0.0f, 0.0f, 0.0f, 0.0f), as, bs, cs, false, false));
        // whole matrices passed as alpha and beta
        assertThrows(RuntimeException.class,
                () -> exec(Nd4j.ones(DataType.FLOAT, M, K), Nd4j.ones(DataType.FLOAT, K, N), as, bs, cs, false, false));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGradients(Nd4jBackend backend) {
        List<String> failed = new ArrayList<>();
        for (boolean transA : BOOLS) {
            for (boolean transB : BOOLS) {
                for (boolean perEntryAlpha : BOOLS) {
                    Nd4j.getRandom().setSeed(12345);
                    SameDiff sd = SameDiff.create();
                    INDArray alphaArr = perEntryAlpha ? Nd4j.createFromArray(0.5, 2.0, -1.0) : Nd4j.scalar(1.5);
                    SDVariable alpha = sd.var("alpha", alphaArr);
                    // beta scales only the op's implicit zero C, so it never reaches the output: a constant zero
                    SDVariable beta = sd.constant("beta", Nd4j.scalar(0.0));

                    INDArray[] aArr = new INDArray[BS];
                    INDArray[] bArr = new INDArray[BS];
                    SDVariable[] as = new SDVariable[BS];
                    SDVariable[] bs = new SDVariable[BS];
                    for (int e = 0; e < BS; e++) {
                        aArr[e] = transA ? Nd4j.rand(DataType.DOUBLE, K, M) : Nd4j.rand(DataType.DOUBLE, M, K);
                        bArr[e] = transB ? Nd4j.rand(DataType.DOUBLE, N, K) : Nd4j.rand(DataType.DOUBLE, K, N);
                        as[e] = sd.var("a" + e, aArr[e]);
                        bs[e] = sd.var("b" + e, bArr[e]);
                    }

                    SDVariable[] out = sd.batchMmul(alpha, beta, as, bs, transA, transB);
                    SDVariable loss = null;
                    for (SDVariable product : out) {
                        SDVariable term = product.std(true);
                        loss = loss == null ? term : loss.add(term);
                    }
                    loss.markAsLoss();

                    String name = "tA=" + transA + " tB=" + transB + " alpha=" + (perEntryAlpha ? "per-entry" : "shared");
                    TestCase tc = new TestCase(sd).testName(name);
                    for (int e = 0; e < BS; e++) {
                        double alphaValue = alphaArr.getDouble(perEntryAlpha ? e : 0);
                        tc.expected(out[e], reference(aArr[e], bArr[e], transA, transB, alphaValue));
                    }
                    String err = OpValidation.validate(tc, true);
                    if (err != null) failed.add(name + ": " + err);
                }
            }
        }
        assertTrue(failed.isEmpty(), failed.size() + " failures:\n" + String.join("\n", failed));
    }
}
