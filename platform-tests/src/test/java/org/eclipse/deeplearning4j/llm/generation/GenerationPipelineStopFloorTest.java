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

package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.generation.sampling.StopTokenSuppression;
import org.eclipse.deeplearning4j.llm.sampling.TokenSampleReference;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.Set;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The {@code GenerationPipeline} min-new-tokens stop floor on the device. The former
 * {@code suppressStopsUnderFloor} copied the sampled logits row to the host, wrote -1e9 into every
 * stop id and copied it back on every decode step under the floor. The floor is now the native
 * stop-token suppression ({@link StopTokenSuppression}), carried as the decode-policy Int-args
 * tail of the first native sampler launch of the step:
 * <ul>
 *   <li>{@link GenerationPipeline#stopFloor} builds exactly the native gate from the sampling
 *       config, the generated count and the configured stop ids;</li>
 *   <li>the constrained (host-masker) path reads a row the suppression op wrote in place of its
 *       plain row copy ({@link SamplerUtils#suppressStopTokensCopy});</li>
 *   <li>the unconstrained greedy pick carries the floor on its {@code token_sample} launch, and the
 *       stochastic pick on its first filter launch or - with no filter - on every
 *       {@code token_sample} launch ({@link SamplerUtils#applyPreSampleFiltersForPick} plus
 *       {@link SamplerUtils#pickSuppression});</li>
 *   <li>the debug top-5 log ranks on the device and reads back five values and five ids.</li>
 * </ul>
 * Every device result is checked against the host reference that writes the dtype mask sentinel
 * into each in-range stop id first, on an interior row of a rank-3 {@code [1, S, V]} logits tensor
 * (an offset view, as the decode loop samples it). The caller's logits are never modified.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class GenerationPipelineStopFloorTest extends BaseNd4jTestWithBackends {

    private static final int VOCAB = 48;
    private static final int SEQ = 3;
    private static final int POS = 1;
    private static final int EOS = 2;
    private static final int STOP = 17;
    /** In-range stops plus ids the native gate skips (out of range). */
    private static final int[] STOP_IDS = {EOS, STOP, -1, VOCAB, VOCAB + 5};
    private static final int[] HISTORY = {EOS, 5, 5, STOP, 9, 30};
    private static final long[] SEEDS = {7L, 4242L, 123456789L};
    private static final DataType[] TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    private static Set<Integer> stopSet() {
        Set<Integer> ids = new LinkedHashSet<>();
        for (int id : STOP_IDS) ids.add(id);
        return ids;
    }

    /** min-new-tokens 3 with one token generated: the floor is open. */
    private static StopTokenSuppression openFloor() {
        return GenerationPipeline.stopFloor(
                SamplingConfig.builder().minNewTokens(3).build(), 1, stopSet());
    }

    /** {@code [1, SEQ, VOCAB]} logits; at every position the two stop ids are the largest logits. */
    private static float[][][] rawLogits() {
        float[][][] raw = new float[1][SEQ][VOCAB];
        for (int s = 0; s < SEQ; s++) {
            for (int v = 0; v < VOCAB; v++) {
                raw[0][s][v] = (float) (1.5 * Math.sin(v * 0.37 + s * 0.9) - 0.013 * v);
            }
            raw[0][s][EOS] = 6.0f + s;
            raw[0][s][STOP] = 5.5f + s;
        }
        return raw;
    }

    private static INDArray logits(DataType type) {
        INDArray floats = Nd4j.createFromArray(rawLogits());
        if (type == DataType.FLOAT) {
            return floats;
        }
        try (INDArray ignored = floats) {
            return floats.castTo(type);
        }
    }

    private static INDArray sampledRow(INDArray logits) {
        return logits.get(NDArrayIndex.point(0), NDArrayIndex.point(POS), NDArrayIndex.all());
    }

    private static float[] hostSuppressed(float[] stored, DataType type) {
        float[] out = stored.clone();
        for (int id : STOP_IDS) {
            if (id >= 0 && id < out.length) out[id] = TokenSampleReference.maskSentinel(type);
        }
        return out;
    }

    private static INDArray typedRow(float[] values, DataType type) {
        INDArray floats = Nd4j.createFromArray(values.clone());
        if (type == DataType.FLOAT) {
            return floats;
        }
        try (INDArray ignored = floats) {
            return floats.castTo(type);
        }
    }

    // ------------------------------------------------------------------ gate

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stopFloorIsTheNativeGate(Nd4jBackend backend) {
        final SamplingConfig floor3 = SamplingConfig.builder().minNewTokens(3).build();
        final Set<Integer> withNull = new HashSet<>(stopSet());
        withNull.add(null);

        StopTokenSuppression open = GenerationPipeline.stopFloor(floor3, 2, withNull);
        assertTrue(open.gateOpen(), "2 < 3 generated: open");
        assertEquals(3, open.getMinNewTokens());
        assertEquals(2, open.getGeneratedTokenOffset());
        int[] ids = open.getStopTokenIds();
        Arrays.sort(ids);
        int[] expected = STOP_IDS.clone();
        Arrays.sort(expected);
        assertArrayEquals(expected, ids, "every non-null configured id; the op skips the out-of-range ones");
        assertArrayEquals(new long[]{EOS, STOP}, sortedTail(open), "ids the native step masks");

        assertFalse(GenerationPipeline.stopFloor(floor3, 3, stopSet()).gateOpen(), "floor reached");
        assertFalse(GenerationPipeline.stopFloor(floor3, 7, stopSet()).gateOpen(), "past the floor");
        assertFalse(GenerationPipeline.stopFloor(SamplingConfig.builder().build(), 0, stopSet()).gateOpen(),
                "minNewTokens 0");
        assertFalse(GenerationPipeline.stopFloor(floor3, 0, Collections.emptySet()).gateOpen(), "no stop ids");
        assertFalse(GenerationPipeline.stopFloor(floor3, 0, null).gateOpen(), "null stop ids");
    }

    private static long[] sortedTail(StopTokenSuppression stops) {
        long[] tail = stops.policyTailIds(VOCAB);
        Arrays.sort(tail);
        return tail;
    }

    // ------------------------------------------------------------------ constrained row copy

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void constrainedRowCopyEqualsTheHostSuppressedRow(Nd4jBackend backend) {
        for (DataType type : TYPES) {
            try (INDArray logits = logits(type)) {
                final float[] before = logits.toFloatVector();
                final INDArray view = sampledRow(logits);
                final float[] stored = view.toFloatVector();
                try (INDArray copy = SamplerUtils.suppressStopTokensCopy(view, openFloor())) {
                    assertNotSame(view, copy);
                    assertEquals(type, copy.dataType());
                    assertArrayEquals(hostSuppressed(stored, type), copy.toFloatVector(), 0.0f,
                            type + ": suppressed row copy");
                }
                try (INDArray copy = SamplerUtils.suppressStopTokensCopy(view, StopTokenSuppression.none())) {
                    assertArrayEquals(stored, copy.toFloatVector(), 0.0f, type + ": closed floor is a plain copy");
                }
                assertArrayEquals(before, logits.toFloatVector(), 0.0f, type + ": logits modified");
            }
        }
    }

    // ------------------------------------------------------------------ greedy

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void greedyPickCarriesTheFloorOnItsLaunch(Nd4jBackend backend) {
        for (DataType type : TYPES) {
            try (INDArray logits = logits(type)) {
                final INDArray view = sampledRow(logits);
                final float[] stored = view.toFloatVector();
                try (INDArray slice = view.dup()) {
                    long picked = SamplerUtils.greedyToken(slice, openFloor());
                    assertEquals(TokenSampleReference.greedy(hostSuppressed(stored, type), type), picked,
                            type + ": greedy over the host-suppressed row");
                    assertTrue(picked != EOS && picked != STOP, type + ": a stop was picked under the floor");
                    assertEquals(EOS, SamplerUtils.greedyToken(slice, StopTokenSuppression.none()),
                            type + ": without the floor the argmax is EOS");
                    assertArrayEquals(stored, slice.toFloatVector(), 0.0f, type + ": the pick wrote the row");
                }
            }
        }
    }

    // ------------------------------------------------------------------ stochastic

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stochasticPickEqualsTheHostSuppressedChain(Nd4jBackend backend) {
        final SamplingConfig[] configs = {
                sampling().build(),                                              // floor on token_sample
                sampling().repetitionPenalty(1.2).frequencyPenalty(0.3).build(), // floor on sampling_penalties
                sampling().minP(0.05).build(),                                   // floor on sampling_penalties
                sampling().typicalP(0.9).build(),                                // floor on typical_p_filter
                sampling().xtcProbability(1.0).xtcThreshold(0.05).build()};      // floor on xtc_filter
        for (DataType type : TYPES) {
            for (SamplingConfig config : configs) {
                for (long seed : SEEDS) {
                    final String where = type + " " + config + " seed=" + seed;
                    try (INDArray logits = logits(type)) {
                        final INDArray view = sampledRow(logits);
                        final float[] stored = view.toFloatVector();
                        try (INDArray slice = view.dup();
                             INDArray reference = typedRow(hostSuppressed(stored, type), type)) {
                            final StopTokenSuppression floor = openFloor();
                            INDArray filtered = SamplerUtils.applyPreSampleFiltersForPick(
                                    slice, config, HISTORY, seed, floor);
                            StopTokenSuppression pickStops = SamplerUtils.pickSuppression(config, HISTORY, floor);
                            INDArray referenceFiltered = SamplerUtils.applyPreSampleFilters(
                                    reference, config, HISTORY, seed);
                            try {
                                if (filtered == slice) {
                                    assertSame(floor, pickStops, where + ": no filter ran, the pick carries the floor");
                                    assertSame(reference, referenceFiltered, where);
                                } else {
                                    assertFalse(pickStops.gateOpen(), where + ": the filter launch carried the floor");
                                    assertArrayEquals(referenceFiltered.toFloatVector(), filtered.toFloatVector(), 0.0f,
                                            where + ": filtered row vs host-suppressed chain");
                                }
                                long device = SamplerUtils.sampleFilteredToken(filtered, config, seed, pickStops);
                                long host = SamplerUtils.sampleFilteredToken(referenceFiltered, config, seed);
                                assertEquals(host, device, where + ": pick vs host-suppressed chain");
                                assertTrue(device != EOS && device != STOP, where + ": a stop was sampled");
                                assertArrayEquals(stored, slice.toFloatVector(), 0.0f, where + ": slice modified");
                            } finally {
                                if (filtered != slice) filtered.close();
                                if (referenceFiltered != reference) referenceFiltered.close();
                            }
                        }
                    }
                }
            }
        }
    }

    private static SamplingConfig.SamplingConfigBuilder sampling() {
        return SamplingConfig.builder().doSample(true).temperature(0.9).topK(0).topP(0.95);
    }

    // ------------------------------------------------------------------ debug top-5

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void topFiveRanksOnTheDeviceAfterTheFloor(Nd4jBackend backend) {
        try (INDArray logits = logits(DataType.FLOAT)) {
            final float[] before = logits.toFloatVector();
            final float[] stored = sampledRow(logits).toFloatVector();
            assertEquals(topFive(hostSuppressed(stored, DataType.FLOAT)),
                    GenerationPipeline.topKSummary(logits, POS, openFloor()), "top-5 under the floor");
            assertEquals(topFive(stored),
                    GenerationPipeline.topKSummary(logits, POS, StopTokenSuppression.none()), "top-5 without a floor");
            assertArrayEquals(before, logits.toFloatVector(), 0.0f, "logits modified");
        }
    }

    /** The former host sort's output: descending logit, " id:value" with two decimals. */
    private static String topFive(float[] row) {
        int[] order = IntStream.range(0, row.length).boxed()
                .sorted(Comparator.comparingDouble((Integer i) -> row[i]).reversed())
                .mapToInt(Integer::intValue).toArray();
        StringBuilder sb = new StringBuilder();
        for (int k = 0; k < 5; k++) {
            sb.append(String.format(" %d:%.2f", order[k], (double) row[order[k]]));
        }
        return sb.toString();
    }
}
