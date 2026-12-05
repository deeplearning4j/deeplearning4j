/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.eclipse.deeplearning4j.nd4j.linalg.mixed.HelperEngineTiming;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * ADR-0141 "A written input and an output" on the eager path: gated_delta_rule's stateIn (a written input under the commit
 * flag) against its stateOut, three layouts of the same [1, 2, 8, 32] FLOAT state, each the even / odd columns of a
 * wider buffer (byte strides [4096, 2048, 256, 8] or [2112, 1056, 132, 4]):
 * <ul>
 *   <li>baseline: stateIn the even columns of one [1, 2, 8, 64] buffer, stateOut the odd columns of ANOTHER;</li>
 *   <li>interleaved: stateIn the even and stateOut the odd columns of the SAME buffer: disjoint (gcd of the byte strides
 *       8, offset residue 4, each element 4 bytes: array/ArrayByteOverlap.h DISJOINT), so it must run exactly as the
 *       baseline -- the same helper, the same bits, and the same bits as a dense call;</li>
 *   <li>partial overlap: stateIn columns [0, 32) and stateOut columns [1, 33) of one [1, 2, 8, 33] buffer (residue 0 of
 *       gcd 4): every compiled lane refuses the binding before any device work (graph/WrittenInputOverlap.h), no helper
 *       runs, and native THROWs its own "stateIn partially overlaps stateOut".</li>
 * </ul>
 * The shapes give y 1024 elements, the CPU-MLIR eager helper's element floor, so the baseline is a helper call on an
 * artifact that has it ({@link HelperEngineTiming}); on one without a gated_delta_rule helper both run native, and the
 * equalities still hold.
 */
class GatedDeltaRuleWrittenInputOverlapTest {
    private static final int B = 1, L = 16, H = 2, DK = 8, DV = 32;
    private static final String OP = "gated_delta_rule";

    @ParameterizedTest(name = "flag={0}")
    @ValueSource(ints = {0, 1})
    void interleavedStateRunsAsTheBaselineAndPartialOverlapIsRefused(int flag) {
        Random rng = new Random(20261130L + flag);
        INDArray q = random(rng, 1f, B, L, H, DK);
        INDArray k = random(rng, 0.2f, B, L, H, DK);
        INDArray v = random(rng, 4f, B, L, H, DV);
        INDArray beta = Nd4j.rand(DataType.FLOAT, B, L, H);
        INDArray gate = random(rng, 0.1f, B, L, H).subi(0.2);
        INDArray state = random(rng, 1f, B, H, DK, DV);
        INDArray length = Nd4j.scalar(DataType.INT64, (long) L);
        INDArray commit = Nd4j.scalar(DataType.INT, flag);

        // Dense reference.
        INDArray denseIn = state.dup();
        INDArray[] dense = Nd4j.exec(new GatedDeltaRule(q, k, v, beta, gate, denseIn, length, commit));

        // Baseline: the same strided layouts over two buffers.
        INDArray bufferA = Nd4j.zeros(DataType.FLOAT, B, H, DK, 2 * DV);
        INDArray bufferB = Nd4j.zeros(DataType.FLOAT, B, H, DK, 2 * DV);
        INDArray baselineIn = even(bufferA).assign(state);
        INDArray baselineOut = odd(bufferB);
        INDArray baselineY = Nd4j.create(DataType.FLOAT, B, L, H, DV);
        boolean baselineHelper = HelperEngineTiming.helperRanOn(OP, HelperEngineTiming.MLIR,
                () -> exec(q, k, v, beta, gate, baselineIn, length, commit, baselineY, baselineOut));

        // Interleaved: one buffer, disjoint columns.
        INDArray shared = Nd4j.zeros(DataType.FLOAT, B, H, DK, 2 * DV);
        INDArray interleavedIn = even(shared).assign(state);
        INDArray interleavedOut = odd(shared);
        INDArray interleavedY = Nd4j.create(DataType.FLOAT, B, L, H, DV);
        boolean interleavedHelper = HelperEngineTiming.helperRanOn(OP, HelperEngineTiming.MLIR,
                () -> exec(q, k, v, beta, gate, interleavedIn, length, commit, interleavedY, interleavedOut));

        String context = "flag=" + flag;
        assertEquals(baselineHelper, interleavedHelper,
                context + ": a disjoint interleaving must take the baseline's route (the overlap refusal fired?)");
        assertBits(context + " baseline y", dense[0], baselineY);
        assertBits(context + " baseline stateOut", dense[1], baselineOut);
        assertBits(context + " baseline stateIn", denseIn, baselineIn);
        assertBits(context + " interleaved y", baselineY, interleavedY);
        assertBits(context + " interleaved stateOut", baselineOut, interleavedOut);
        assertBits(context + " interleaved stateIn", baselineIn, interleavedIn);

        // Partial overlap: refused by every compiled lane, thrown by native.
        INDArray narrow = Nd4j.zeros(DataType.FLOAT, B, H, DK, DV + 1);
        INDArray overlapIn = narrow.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                NDArrayIndex.interval(0, DV));
        overlapIn.assign(state);
        INDArray overlapOut = narrow.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                NDArrayIndex.interval(1, DV + 1));
        INDArray overlapY = Nd4j.create(DataType.FLOAT, B, L, H, DV);
        final Throwable[] thrown = {null};
        boolean overlapHelper = HelperEngineTiming.anyHelperRan(OP, () -> {
            try {
                exec(q, k, v, beta, gate, overlapIn, length, commit, overlapY, overlapOut);
            } catch (RuntimeException e) {
                thrown[0] = e;
            }
        });
        assertFalse(overlapHelper, context + ": a helper ran a partially overlapping stateIn / stateOut");
        if (thrown[0] == null) fail(context + ": a partially overlapping stateIn / stateOut was not refused");
        assertTrue(chainMentions(thrown[0], "partially overlaps"),
                context + ": expected native's \"stateIn partially overlaps stateOut\", got " + thrown[0]);
    }

    private static void exec(INDArray q, INDArray k, INDArray v, INDArray beta, INDArray gate, INDArray stateIn,
                             INDArray length, INDArray commit, INDArray y, INDArray stateOut) {
        GatedDeltaRule op = new GatedDeltaRule(q, k, v, beta, gate, stateIn, length, commit);
        op.addOutputArgument(y, stateOut);
        Nd4j.exec(op);
    }

    private static INDArray even(INDArray buffer) {
        return buffer.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * DV));
    }

    private static INDArray odd(INDArray buffer) {
        return buffer.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(1, 2, 2 * DV));
    }

    private static boolean chainMentions(Throwable error, String text) {
        for (Throwable t = error; t != null; t = t.getCause()) {
            if (t.getMessage() != null && t.getMessage().contains(text)) return true;
        }
        return false;
    }

    private static INDArray random(Random rng, float scale, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) values[i] = (rng.nextFloat() * 2f - 1f) * scale;
        return Nd4j.create(values, shape, 'c');
    }

    private static void assertBits(String what, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        float[] e = expected.dup('c').data().asFloat();
        float[] a = actual.dup('c').data().asFloat();
        for (int i = 0; i < e.length; i++) {
            assertEquals(Float.floatToRawIntBits(e[i]), Float.floatToRawIntBits(a[i]),
                    what + ": element " + i + " expected " + e[i] + " got " + a[i]);
        }
    }
}
