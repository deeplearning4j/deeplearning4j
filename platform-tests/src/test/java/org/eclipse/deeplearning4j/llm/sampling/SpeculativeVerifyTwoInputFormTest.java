/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.llm.sampling;

import org.eclipse.deeplearning4j.llm.sampling.SampledSpeculationReference.Verification;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SpeculativeVerify;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The two-input (point-mass) form of {@code speculative_verify}: {@code SpeculativeVerify(targetProbs, draftTokenIds,
 * rootSeed, rowBase)}, the n-gram proposer's call. Input 1 is then the INT64 draft ids, which the op's descriptor
 * must admit at that position (native's validateDataTypes checks input types by position, so a descriptor typed only
 * for the three-input layout rejected every two-input call). Each verification is held exactly to
 * {@link SampledSpeculationReference#verify} over the uniforms of the documented Philox rows, on the target rows read
 * back from the very array that was executed.
 *
 * <p>Every case names the backend whose helper it runs. It is skipped only outside that backend's own batch; inside
 * it the case runs, so a missing device or any failure FAILS.</p>
 */
public class SpeculativeVerifyTwoInputFormTest {
    private static final int K = 3;
    private static final int V = 7;
    /** Every draft-id type the op admits besides INT64: each reads ids below 2^63 exactly. */
    private static final DataType[] WIDENED_ID_TYPES = {
            DataType.BYTE, DataType.SHORT, DataType.INT, DataType.UBYTE, DataType.UINT16, DataType.UINT32,
            DataType.UINT64};
    /** The signed ones, which can carry the negative id that ends a proposal. */
    private static final DataType[] SIGNED_WIDENED_ID_TYPES = {DataType.BYTE, DataType.SHORT, DataType.INT};

    // ---------------------------------------------------------------------------------------
    // The two-input form runs and matches the reference
    // ---------------------------------------------------------------------------------------

    @ParameterizedTest(name = "two-input sweep/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void twoInputFormMatchesTheReferenceOverManyWindows(String backend) {
        requireBackend(backend);
        Random random = new Random(20261126L);
        for (long rowBase : new long[] {SpeculativeVerify.DEFAULT_ROW_BASE, 5L}) {
            for (long s = 1; s <= 64; s++) {
                long root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(1_234_567L + s), s);
                float[] flat = new float[(K + 1) * V];
                for (int r = 0; r <= K; r++) {
                    float sum = 0.0f;
                    for (int v = 0; v < V; v++) {
                        flat[r * V + v] = random.nextInt(4) == 0 ? 0.0f : random.nextFloat();
                        sum += flat[r * V + v];
                    }
                    if (sum == 0.0f) {
                        flat[r * V] = 1.0f;
                        sum = 1.0f;
                    }
                    for (int v = 0; v < V; v++) flat[r * V + v] /= sum;
                }
                long[] drafts = new long[K];
                for (int r = 0; r < K; r++) drafts[r] = random.nextInt(V);
                assertMatchesReference(flat, drafts, root, rowBase, "root " + root + ", rowBase " + rowBase);
            }
        }
    }

    @ParameterizedTest(name = "two-input accepts a full-mass draft/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void aDraftHoldingItsRowsWholeMassIsAlwaysAccepted(String backend) {
        requireBackend(backend);
        long[] drafts = {4L, 0L, 6L};
        float[] flat = new float[(K + 1) * V];
        for (int r = 0; r < K; r++) flat[r * V + (int) drafts[r]] = 1.0f;
        flat[K * V + 2] = 0.25f;
        flat[K * V + 5] = 0.75f;
        long root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(77L), 1L);
        Verification v = assertMatchesReference(flat, drafts, root, SpeculativeVerify.DEFAULT_ROW_BASE, "full mass");
        assertEquals(K, v.numAccepted, "u < 1 = p(d) accepts every draft: " + v);
        assertArrayEquals(drafts, Arrays.copyOf(v.tokens, K));
        assertTrue(v.tokens[K] == 2L || v.tokens[K] == 5L, "the bonus token is drawn from row K: " + v);
    }

    @ParameterizedTest(name = "two-input rejects a massless draft/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void aDraftWithoutTargetMassIsRejectedAndTheTokenComesFromTheResidual(String backend) {
        requireBackend(backend);
        long[] drafts = {3L, 1L, 1L};
        float[] flat = new float[(K + 1) * V];
        for (int r = 0; r <= K; r++) {
            flat[r * V + 1] = 0.5f;
            flat[r * V + 6] = 0.5f;
        }
        long root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(91L), 2L);
        Verification v = assertMatchesReference(flat, drafts, root, SpeculativeVerify.DEFAULT_ROW_BASE, "no mass");
        assertEquals(0, v.numAccepted, "p(d_0) = 0 rejects the first draft: " + v);
        assertTrue(v.tokens[0] == 1L || v.tokens[0] == 6L, "the residual of row 0 is its own mass: " + v);
        for (int i = 1; i <= K; i++) assertEquals(-1L, v.tokens[i], "-1 after the emitted token: " + v);
    }

    @ParameterizedTest(name = "two-input negative id ends the proposal/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void aNegativeDraftIdEndsTheProposal(String backend) {
        requireBackend(backend);
        long[] drafts = {1L, -1L, 2L};
        float[] flat = new float[(K + 1) * V];
        flat[1] = 1.0f;
        flat[V + 2] = 0.5f;
        flat[V + 3] = 0.5f;
        flat[2 * V + 2] = 1.0f;
        flat[3 * V] = 1.0f;
        long root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(5L), 4L);
        Verification v = assertMatchesReference(flat, drafts, root, SpeculativeVerify.DEFAULT_ROW_BASE, "negative id");
        assertEquals(1, v.numAccepted, "only the leading draft is proposed: " + v);
        assertEquals(1L, v.tokens[0]);
        assertTrue(v.tokens[1] == 2L || v.tokens[1] == 3L, "the bonus row is row 1: " + v);
    }

    // ---------------------------------------------------------------------------------------
    // Every integer id type INT64 holds exactly verifies like INT64
    // ---------------------------------------------------------------------------------------

    @ParameterizedTest(name = "two-input integer id types/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void everyAdmittedIntegerIdTypeMatchesTheReference(String backend) {
        requireBackend(backend);
        Random random = new Random(20261127L);
        for (DataType idType : WIDENED_ID_TYPES) {
            for (long s = 1; s <= 16; s++) {
                long root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(7_654_321L + s), s);
                float[] flat = new float[(K + 1) * V];
                for (int r = 0; r <= K; r++) {
                    float sum = 0.0f;
                    for (int v = 0; v < V; v++) {
                        flat[r * V + v] = random.nextInt(3) == 0 ? 0.0f : random.nextFloat();
                        sum += flat[r * V + v];
                    }
                    if (sum == 0.0f) {
                        flat[r * V] = 1.0f;
                        sum = 1.0f;
                    }
                    for (int v = 0; v < V; v++) flat[r * V + v] /= sum;
                }
                long[] drafts = new long[K];
                for (int r = 0; r < K; r++) drafts[r] = random.nextInt(V);
                assertMatchesReference(flat, drafts, idType, root, SpeculativeVerify.DEFAULT_ROW_BASE,
                        idType + ", root " + root);
            }
        }
    }

    @ParameterizedTest(name = "two-input signed id types end the proposal/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void aNegativeIdOfEverySignedTypeEndsTheProposal(String backend) {
        requireBackend(backend);
        long[] drafts = {1L, -1L, 2L};
        float[] flat = new float[(K + 1) * V];
        flat[1] = 1.0f;
        flat[V + 2] = 0.5f;
        flat[V + 3] = 0.5f;
        flat[2 * V + 2] = 1.0f;
        flat[3 * V] = 1.0f;
        long root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(5L), 4L);
        for (DataType idType : SIGNED_WIDENED_ID_TYPES) {
            Verification v = assertMatchesReference(flat, drafts, idType, root, SpeculativeVerify.DEFAULT_ROW_BASE,
                    idType + " negative id");
            assertEquals(1, v.numAccepted, idType + ": only the leading draft is proposed: " + v);
        }
    }

    @ParameterizedTest(name = "three-input integer id types/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void threeInputFormGivesTheInt64ResultForEveryAdmittedIdType(String backend) {
        requireBackend(backend);
        Random random = new Random(20261128L);
        float[] targetFlat = new float[(K + 1) * V];
        float[] draftFlat = new float[K * V];
        for (int i = 0; i < targetFlat.length; i++) targetFlat[i] = random.nextFloat() + 0.01f;
        for (int i = 0; i < draftFlat.length; i++) draftFlat[i] = random.nextFloat() + 0.01f;
        for (int r = 0; r <= K; r++) normalizeRow(targetFlat, r);
        for (int r = 0; r < K; r++) normalizeRow(draftFlat, r);
        INDArray target = Nd4j.create(targetFlat, new long[] {1, K + 1, V}, DataType.FLOAT);
        INDArray draftProbs = Nd4j.create(draftFlat, new long[] {1, K, V}, DataType.FLOAT);
        long[] drafts = {2L, 5L, 0L};
        long root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(13L), 3L);
        INDArray[] expected = Nd4j.exec(new SpeculativeVerify(target, draftProbs, Nd4j.createFromArray(drafts), root,
                SpeculativeVerify.DEFAULT_ROW_BASE));
        long[] expectedTokens = expected[0].dup().data().asLong();
        for (DataType idType : WIDENED_ID_TYPES) {
            INDArray ids = Nd4j.createFromArray(drafts).castTo(idType);
            assertEquals(idType, ids.dataType());
            INDArray[] out = Nd4j.exec(new SpeculativeVerify(target, draftProbs, ids, root,
                    SpeculativeVerify.DEFAULT_ROW_BASE));
            assertArrayEquals(expectedTokens, out[0].dup().data().asLong(), idType + " tokens");
            assertEquals(expected[1].getLong(0), out[1].getLong(0), idType + " accepted");
        }
    }

    // ---------------------------------------------------------------------------------------
    // The ids hold K elements of any rank (the op's lengthOf == K), read flat in C order
    // ---------------------------------------------------------------------------------------

    @ParameterizedTest(name = "two-input ids of any rank holding K elements/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void idsOfAnyRankHoldingKElementsVerifyLikeTheFlatIds(String backend) {
        requireBackend(backend);
        Random random = new Random(20261130L);
        float[] flat = new float[(K + 1) * V];
        for (int i = 0; i < flat.length; i++) flat[i] = random.nextInt(3) == 0 ? 0.0f : random.nextFloat() + 0.01f;
        for (int r = 0; r <= K; r++) flat[r * V] += 0.01f;
        for (int r = 0; r <= K; r++) normalizeRow(flat, r);
        long[] drafts = {3L, 0L, 5L};
        INDArray target = Nd4j.create(flat, new long[] {1, K + 1, V}, DataType.FLOAT);
        for (long s = 1; s <= 8; s++) {
            long root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(4_242L + s), s);
            assertMatchesReference(flat, drafts, root, SpeculativeVerify.DEFAULT_ROW_BASE, "flat [K], root " + root);
            INDArray[] expected = Nd4j.exec(new SpeculativeVerify(target, Nd4j.createFromArray(drafts), root,
                    SpeculativeVerify.DEFAULT_ROW_BASE));
            for (long[] shape : new long[][] {{1, K}, {K, 1}, {1, 1, K}}) {
                INDArray ids = Nd4j.createFromArray(drafts).reshape(shape);
                INDArray[] out = Nd4j.exec(new SpeculativeVerify(target, ids, root, SpeculativeVerify.DEFAULT_ROW_BASE));
                String what = Arrays.toString(shape) + " ids, root " + root;
                assertArrayEquals(expected[0].dup().data().asLong(), out[0].dup().data().asLong(), what + " tokens");
                assertEquals(expected[1].getLong(0), out[1].getLong(0), what + " accepted");
            }
        }
    }

    @ParameterizedTest(name = "two-input scalar id with K = 1/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void aScalarIdIsTheSingleDraftWhenKIsOne(String backend) {
        requireBackend(backend);
        float[] flat = new float[2 * V];
        flat[2] = 0.375f;
        flat[4] = 0.625f;
        flat[V + 1] = 0.5f;
        flat[V + 6] = 0.5f;
        INDArray target = Nd4j.create(flat, new long[] {1, 2, V}, DataType.FLOAT);
        for (long s = 1; s <= 8; s++) {
            long root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(919L + s), s);
            for (long draft : new long[] {2L, 4L, 3L}) {
                INDArray[] out = Nd4j.exec(new SpeculativeVerify(target, Nd4j.scalar(draft), root,
                        SpeculativeVerify.DEFAULT_ROW_BASE));
                float[][] rows = {Arrays.copyOfRange(flat, 0, V), Arrays.copyOfRange(flat, V, 2 * V)};
                Verification expected = SampledSpeculationReference.verify(rows, null, new long[] {draft},
                        SampledSpeculationReference.uniforms(root, SpeculativeVerify.DEFAULT_ROW_BASE, 2));
                String what = "scalar id " + draft + ", root " + root;
                assertArrayEquals(new long[] {1, 2}, out[0].shape(), what);
                assertArrayEquals(expected.tokens, out[0].dup().data().asLong(), what + ": reference " + expected);
                assertEquals(expected.numAccepted, out[1].getLong(0), what + ": accepted, reference " + expected);
            }
        }
    }

    @ParameterizedTest(name = "two-input ids whose count is not K rejected/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void idsWhoseElementCountIsNotKAreRejected(String backend) {
        requireBackend(backend);
        INDArray target = Nd4j.valueArrayOf(new long[] {1, K + 1, V}, 1.0 / V, DataType.FLOAT);
        long root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(3L), 1L);
        // [K, 2] leads with K but holds 2K ids; [K - 1] holds too few.
        INDArray[] malformed = {Nd4j.createFromArray(new long[][] {{0L, 1L}, {2L, 3L}, {4L, 5L}}),
                Nd4j.createFromArray(0L, 1L)};
        for (INDArray ids : malformed) {
            assertThrows(RuntimeException.class,
                    () -> Nd4j.exec(new SpeculativeVerify(target, ids, root, SpeculativeVerify.DEFAULT_ROW_BASE)),
                    Arrays.toString(ids.shape()) + " ids: the op takes exactly K draft ids");
        }
    }

    // ---------------------------------------------------------------------------------------
    // The per-form dtype rule still rejects malformed calls
    // ---------------------------------------------------------------------------------------

    @ParameterizedTest(name = "two-input UINT64 ids beyond 2^63 are out-of-vocab drafts/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void uint64IdsBeyondInt64AreRejectedLikeAnOutOfVocabId(String backend) {
        requireBackend(backend);
        Random random = new Random(20261129L);
        float[] flat = new float[(K + 1) * V];
        for (int i = 0; i < flat.length; i++) flat[i] = random.nextFloat() + 0.01f;
        for (int r = 0; r <= K; r++) normalizeRow(flat, r);
        INDArray target = Nd4j.create(flat, new long[] {1, K + 1, V}, DataType.FLOAT);
        // As UINT64 bits: Long.MIN_VALUE is 2^63 and -1 is 2^64 - 1 (castTo keeps the two's-complement bits).
        for (long huge : new long[] {Long.MIN_VALUE, -1L}) {
            for (int at = 0; at < K; at++) {
                long[] wide = {2L, 4L, 1L};
                long[] outOfVocab = {2L, 4L, 1L};
                wide[at] = huge;
                outOfVocab[at] = V;
                long root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(31L + at), 2L);
                INDArray[] expected = Nd4j.exec(new SpeculativeVerify(target, Nd4j.createFromArray(outOfVocab), root,
                        SpeculativeVerify.DEFAULT_ROW_BASE));
                INDArray ids = Nd4j.createFromArray(wide).castTo(DataType.UINT64);
                assertEquals(DataType.UINT64, ids.dataType());
                INDArray[] out = Nd4j.exec(new SpeculativeVerify(target, ids, root, SpeculativeVerify.DEFAULT_ROW_BASE));
                String what = Long.toUnsignedString(huge) + " at round " + at;
                assertArrayEquals(expected[0].dup().data().asLong(), out[0].dup().data().asLong(), what + " tokens");
                assertEquals(expected[1].getLong(0), out[1].getLong(0), what + " accepted");
                assertTrue(out[1].getLong(0) <= at, what + ": the draft beyond the vocab is never accepted");
            }
        }
    }

    @ParameterizedTest(name = "three-input INT64 draftProbs rejected/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void threeInputFormRejectsIntegerDraftDistributions(String backend) {
        requireBackend(backend);
        INDArray target = Nd4j.valueArrayOf(new long[] {1, K + 1, V}, 1.0 / V, DataType.FLOAT);
        INDArray draftProbs = Nd4j.zeros(DataType.INT64, 1, K, V);
        INDArray ids = Nd4j.createFromArray(0L, 1L, 2L);
        long root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(3L), 1L);
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(new SpeculativeVerify(target, draftProbs, ids, root, SpeculativeVerify.DEFAULT_ROW_BASE)),
                "input 1 admits INT64 only as the two-input form's ids, never as draft distributions");
    }

    @ParameterizedTest(name = "two-input float ids rejected/{0}")
    @ValueSource(strings = {"native", "cuda"})
    public void twoInputFormRejectsFloatingDraftIds(String backend) {
        requireBackend(backend);
        INDArray target = Nd4j.valueArrayOf(new long[] {1, K + 1, V}, 1.0 / V, DataType.FLOAT);
        INDArray ids = Nd4j.createFromArray(0.0f, 1.0f, 2.0f);
        long root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(3L), 1L);
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(new SpeculativeVerify(target, ids, root, SpeculativeVerify.DEFAULT_ROW_BASE)),
                "the draft ids are integers");
    }

    // ---------------------------------------------------------------------------------------

    /**
     * Runs the two-input op on {@code flat} ([1, K+1, V] FLOAT) and {@code drafts} ([K] INT64) and asserts its outputs
     * equal the reference over the uniforms of rows {@code rowBase .. rowBase + K}. Returns the reference result.
     */
    private static Verification assertMatchesReference(float[] flat, long[] drafts, long root, long rowBase,
                                                       String what) {
        return assertMatchesReference(flat, drafts, DataType.INT64, root, rowBase, what);
    }

    /** As above with the drafts stored as {@code idType}. */
    private static Verification assertMatchesReference(float[] flat, long[] drafts, DataType idType, long root,
                                                       long rowBase, String what) {
        INDArray target = Nd4j.create(flat, new long[] {1, K + 1, V}, DataType.FLOAT);
        INDArray ids = Nd4j.createFromArray(drafts).castTo(idType);
        assertEquals(idType, ids.dataType());
        INDArray[] out = Nd4j.exec(new SpeculativeVerify(target, ids, root, rowBase));
        assertEquals(2, out.length, what);
        assertEquals(DataType.INT64, out[0].dataType(), what);
        assertEquals(DataType.INT64, out[1].dataType(), what);
        assertArrayEquals(new long[] {1, K + 1}, out[0].shape(), what);
        assertEquals(1L, out[1].length(), what);

        // The oracle reads the rows back from the array that was executed.
        float[] executed = target.dup().data().asFloat();
        float[][] rows = new float[K + 1][];
        for (int r = 0; r <= K; r++) rows[r] = Arrays.copyOfRange(executed, r * V, (r + 1) * V);
        Verification expected = SampledSpeculationReference.verify(rows, null, drafts,
                SampledSpeculationReference.uniforms(root, rowBase, K + 1));

        long[] tokens = out[0].dup().data().asLong();
        assertArrayEquals(expected.tokens, tokens, what + ": native " + Arrays.toString(tokens) + ", reference " + expected);
        assertEquals(expected.numAccepted, out[1].getLong(0), what + ": accepted, reference " + expected);
        return expected;
    }

    private static void normalizeRow(float[] flat, int r) {
        float sum = 0.0f;
        for (int v = 0; v < V; v++) sum += flat[r * V + v];
        for (int v = 0; v < V; v++) flat[r * V + v] /= sum;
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
