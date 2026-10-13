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

package org.eclipse.deeplearning4j.llm.generation.sampling;

import lombok.Builder;
import lombok.Getter;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Random;

/**
 * Composite sampler that combines multiple sampling strategies.
 *
 * <p>Each row is sampled ON THE DEVICE by the native {@code token_sample} op - the same op every
 * backend's decode chain runs (CPU, CUDA, Vulkan) - so the logits never leave the device and the
 * only readback is the sampled id. {@link SampledTokenContract#tokenSamplePick} is its host
 * mirror (used by {@link #getDistribution} and the tests). The rule:</p>
 * <ol>
 *   <li>Mask on the RAW (pre-temperature) logit, {@code tokenSampleIsMasked<T, AccT>}: at or
 *       below the dtype sentinel ({@link SampledTokenContract#maskSentinel}). A masked column
 *       weighs exactly 0; a FLOAT {@code -Float.MAX_VALUE} stays unmasked even when temperature
 *       &lt; 1 overflows it to -inf</li>
 *   <li>Temperature: multiply by the f32 inverse temperature (if temperature != 1.0)</li>
 *   <li>Top-K filtering (if topK &gt; 0), ties kept</li>
 *   <li>Softmax with {@code sd_exp}'s clamped exponent, then top-P (nucleus) filtering (if
 *       {@code topP < 1.0}), ties kept</li>
 *   <li>Multinomial pick: first kept column, in index order, whose running mass reaches
 *       {@code u * keptMass}</li>
 * </ol>
 *
 * <p>Arithmetic runs in the native accumulation type (FLOAT for FLOAT/HALF/BFLOAT16, DOUBLE for
 * DOUBLE). The uniform draw is the native {@code tokenSampleUniform(seed, row, 1)}; the seed of
 * each call comes from this sampler's {@link Random} ({@link #nextNativeSeed}), so a seeded
 * sampler is reproducible. With a {@link SamplingConfig} and a device-resident token history
 * ({@link #sample(INDArray, SamplingConfig, INDArray)}) the penalties, min-p, typical-p and XTC
 * run first through the native ops, all under that one seed.</p>
 *
 * <p>A row with no unmasked column (every logit masked by a logits processor, a constraint mask,
 * or by these filters) has no valid candidate: {@link #sample} and {@link #sampleBatch} raise
 * {@link SampledTokenContract.NoValidCandidateException} through
 * {@link SampledTokenContract#requireCandidate}, exactly as {@link GreedySampler} does, instead of
 * running a multinomial over NaN probabilities and returning the last column.</p>
 *
 * <p>This is the most common sampling strategy used in practice,
 * allowing fine-grained control over the trade-off between
 * diversity and quality.</p>
 *
 * <p>Example:</p>
 * <pre>{@code
 * Sampler sampler = CompositeSampler.builder()
 *     .temperature(0.8)
 *     .topK(50)
 *     .topP(0.95)
 *     .build();
 * }</pre>
 *
 * @author Eclipse Deeplearning4j Contributors
 */
@Getter
public class CompositeSampler implements Sampler {

    /** Loop name carried by the no-candidate error. */
    static final String LOOP = "CompositeSampler";
    /** The {@link Sampler} interface carries no decode step; -1 marks it as unknown. */
    static final int UNKNOWN_STEP = -1;

    private final double temperature;
    private final int topK;
    private final double topP;
    private final Random random;

    @Builder
    public CompositeSampler(double temperature, int topK, double topP, Long seed) {
        this.temperature = temperature > 0 ? temperature : 1.0;
        // topK / topP are normalized so that "disabled" is exactly the native inactive state
        // (topK 0, topP 1.0) the host mirror tests for.
        this.topK = topK > 0 ? topK : 0;
        this.topP = (topP > 0 && topP < 1.0) ? topP : 1.0;
        this.random = seed != null ? new Random(seed) : new Random();
    }

    /**
     * Samples one token. {@code [V]} and {@code [1, V]} are one row. For input with more than one
     * row ({@code [N, V]}, or any rank &gt;= 2 read as rows of the last axis) the FIRST row
     * ({@code [0, ..., 0, :]}) is sampled, which is what the pre-contract implementation did:
     * it flattened the softmax of every row and its cumulative scan reached row 0's mass of 1
     * first (its rounding fallback could also return a flattened index past {@code V}; that path
     * is gone). Use {@link #sampleBatch} to sample every row.
     *
     * <p>One native seed from this sampler's stream ({@link #nextNativeSeed}), ONE
     * {@code token_sample} launch on the first row (a view, read in place) and ONE 8-byte readback
     * of the sampled id - the logits never leave the device.</p>
     *
     * @throws SampledTokenContract.NoValidCandidateException when no column is kept (every
     *                                                        column masked)
     * @throws IllegalArgumentException when the logits are not FLOAT, DOUBLE, HALF or BFLOAT16
     */
    @Override
    public int sample(INDArray logits) {
        return sample(logits, nextNativeSeed());
    }

    /**
     * {@link #sample(INDArray)} with an explicit native seed (see {@link SamplerUtils#nativeSeed}):
     * ONE {@code token_sample} launch on the first row, read in place as a view (no copy), and ONE
     * 8-byte readback of the sampled id. The row is sampled with the native per-row draw
     * {@code tokenSampleUniform(seed, 0, DRAW_TARGET)}.
     *
     * @throws SampledTokenContract.NoValidCandidateException when no column is kept
     * @throws IllegalArgumentException when the logits are not FLOAT, DOUBLE, HALF or BFLOAT16
     */
    public int sample(INDArray logits, long seed) {
        return sample(logits, seed, StopTokenSuppression.none());
    }

    /**
     * {@link #sample(INDArray, long)} with the min-new-tokens stop-token suppression carried by
     * the same {@code token_sample} launch (the op masks the stop ids in a device-side working
     * copy before the temperature / top-k / top-p / pick; the input is never written).
     */
    public int sample(INDArray logits, long seed, StopTokenSuppression stops) {
        requireSamplerLogits(logits);
        final int vocabSize = vocabSize(logits);
        final INDArray firstRow = logits.rank() == 1 ? logits : logits.tensorAlongDimension(0, logits.rank() - 1);
        final TokenSample op = new TokenSample(firstRow, temperature, topK, topP, seed);
        final long[] stopIds = SamplerUtils.stopIdsFor(stops, firstRow);
        if (stopIds.length > 0) {
            op.withStopTokenSuppression(stops.getMinNewTokens(), stops.policyTailOffset(), stopIds);
        }
        final INDArray[] out = Nd4j.exec(op);
        final long token = out[0].getLong(0);
        out[0].close();
        return SampledTokenContract.requireCandidate(token, vocabSize, LOOP, UNKNOWN_STEP);
    }

    /**
     * Samples every row of {@code [B, V]} logits ({@code [V]} is one row; rank &gt; 2 is read as
     * {@code [length / V, V]} rows in C order). ONE {@code token_sample} launch for all rows (row
     * {@code b} uses the native per-row draw of one shared seed) and ONE bulk readback of the
     * {@code B} ids; the first row with no kept column raises
     * {@link SampledTokenContract.NoValidCandidateException}.
     */
    @Override
    public int[] sampleBatch(INDArray logits) {
        return sampleBatch(logits, nextNativeSeed());
    }

    /** {@link #sampleBatch(INDArray)} with an explicit native seed. */
    public int[] sampleBatch(INDArray logits, long seed) {
        return sampleBatch(logits, seed, StopTokenSuppression.none());
    }

    /**
     * {@link #sampleBatch(INDArray, long)} with the min-new-tokens stop-token suppression carried
     * by the same {@code token_sample} launch, on every row.
     */
    public int[] sampleBatch(INDArray logits, long seed, StopTokenSuppression stops) {
        if (logits.rank() == 1) {
            return new int[]{sample(logits, seed, stops)};
        }
        requireSamplerLogits(logits);
        final int vocabSize = vocabSize(logits);
        if (logits.rank() == 2) {
            return SamplerUtils.sampleCandidates(logits, temperature, topK, topP, seed, stops, LOOP, UNKNOWN_STEP);
        }
        // The native op would sample only the last sequence position of a rank-3 input; this
        // sampler's contract is every row of the C-order [length / V, V] view.
        final INDArray rows = logits.reshape('c', logits.length() / vocabSize, vocabSize);
        try {
            return SamplerUtils.sampleCandidates(rows, temperature, topK, topP, seed, stops, LOOP, UNKNOWN_STEP);
        } finally {
            if (rows != logits && !rows.isView()) rows.close();
        }
    }

    /**
     * The full native sampling chain for one row with a device-resident penalty history, under
     * ONE native seed shared by every stage - exactly the native {@code tokenSamplePolicy}
     * (CPU/CUDA, and the Vulkan {@code sampleChain}): the min-new-tokens stop-token suppression
     * ({@code stops}) -&gt; {@code sampling_penalties} (repetition / frequency / presence from
     * {@code config}, plus the fused min-p) -&gt; {@code typical_p_filter} -&gt; {@code xtc_filter}
     * (gate draw {@code (seed, row, 0)}) -&gt; {@code token_sample} with this sampler's
     * temperature / top-k / top-p (pick draw {@code (seed, row, 1)}). The suppression rides on
     * the first launched stage (the {@code token_sample} launch when no filter is active). The
     * logits stay on the device; the only readback is the sampled id.
     *
     * @param logits     {@code [V]} or {@code [N, V]} (the first row is sampled)
     * @param config     penalties / min-p / typical-p / XTC; {@code null} samples without them
     * @param historyIds token history already on the device, e.g. the {@code input_ids} the model
     *                   just consumed ({@code [L]} or {@code [1, L]}); null or empty: no penalty
     * @param stops      this step's stop-token suppression; {@link StopTokenSuppression#none()}
     *                   for none
     */
    @Override
    public int sample(INDArray logits, SamplingConfig config, INDArray historyIds, StopTokenSuppression stops) {
        final long seed = nextNativeSeed();
        if (config == null) {
            return sample(logits, seed, stops);
        }
        requireSamplerLogits(logits);
        final INDArray firstRow = logits.rank() == 1 ? logits : logits.tensorAlongDimension(0, logits.rank() - 1);
        final INDArray filtered = SamplerUtils.preSampleStages(firstRow, config, historyIds, seed, stops, false);
        final StopTokenSuppression pickStops = SamplerUtils.filterStageActive(config, historyIds)
                ? StopTokenSuppression.none() : stops;
        try {
            return sample(filtered, seed, pickStops);
        } finally {
            if (filtered != firstRow) filtered.close();
        }
    }

    /**
     * {@link #sample(INDArray, SamplingConfig, INDArray, StopTokenSuppression)} for every row of
     * {@code [B, V]} logits: one launch per active stage for the whole batch and one bulk
     * readback of the B ids. {@code historyIds} is {@code [L]} / {@code [1, L]} (shared) or
     * {@code [B, L]} (per row, {@code -1} pads are not counted); every row shares the step's
     * stop-token suppression.
     */
    @Override
    public int[] sampleBatch(INDArray logits, SamplingConfig config, INDArray historyIds,
                             StopTokenSuppression stops) {
        final long seed = nextNativeSeed();
        if (config == null) {
            return sampleBatch(logits, seed, stops);
        }
        requireSamplerLogits(logits);
        if (logits.rank() > 2) {
            // typical_p_filter / xtc_filter take rank 1 or 2 only; a per-row history needs B rows.
            throw new IllegalArgumentException(LOOP + ": the filtered batch chain takes [V] or [B, V] logits, "
                    + "got shape " + Arrays.toString(logits.shape()));
        }
        final INDArray filtered = SamplerUtils.preSampleStages(logits, config, historyIds, seed, stops, false);
        final StopTokenSuppression pickStops = SamplerUtils.filterStageActive(config, historyIds)
                ? StopTokenSuppression.none() : stops;
        try {
            return sampleBatch(filtered, seed, pickStops);
        } finally {
            if (filtered != logits) filtered.close();
        }
    }

    /**
     * Next native seed of this sampler's stream ({@link SamplerUtils#nativeSeed}): a seeded
     * sampler yields the same seed sequence, so its token stream is reproducible.
     */
    public long nextNativeSeed() {
        return SamplerUtils.nativeSeed(random);
    }

    /**
     * The distribution {@link #sample} draws from, per row, in the input's shape and dtype (the
     * native weights are computed in FLOAT for HALF/BFLOAT16 and cast back): the
     * {@link SampledTokenContract#tokenSampleWeights} of every row - masked, top-K-dropped and
     * top-P-dropped columns are exactly 0 and the kept weights are normalized. A row with no kept
     * column is all zeros; {@link #sample} / {@link #sampleBatch} raise the no-candidate terminal
     * for it.
     */
    @Override
    public INDArray getDistribution(INDArray logits) {
        final DataType type = requireSamplerLogits(logits);
        final int vocabSize = vocabSize(logits);
        final double[] flat = rowMajor(logits);
        final double[] probs = new double[flat.length];
        final double[] row = new double[vocabSize];
        for (int offset = 0; offset < flat.length; offset += vocabSize) {
            System.arraycopy(flat, offset, row, 0, vocabSize);
            final double[] weights = SampledTokenContract.tokenSampleWeights(row, type, temperature, topK, topP);
            System.arraycopy(weights, 0, probs, offset, vocabSize);
        }
        final INDArray distribution = Nd4j.create(probs, logits.shape(), DataType.DOUBLE);
        if (type == DataType.DOUBLE) {
            return distribution;
        }
        try {
            return distribution.castTo(type);
        } finally {
            distribution.close();
        }
    }

    /**
     * The native {@code token_sample} and {@code softmax} ops declare {@code ALL_FLOATS} only, so
     * integer / bool logits were never sampleable; they are rejected here with an explicit
     * message instead of failing inside an op.
     */
    static DataType requireSamplerLogits(INDArray logits) {
        final DataType type = logits.dataType();
        switch (type) {
            case FLOAT:
            case DOUBLE:
            case HALF:
            case BFLOAT16:
                return type;
            default:
                throw new IllegalArgumentException(LOOP + ": logits must be FLOAT, DOUBLE, HALF or BFLOAT16 "
                        + "(the native token_sample / softmax type list), got " + type);
        }
    }

    private static int vocabSize(INDArray logits) {
        final long vocabSize = logits.rank() == 0 ? 0 : logits.size(logits.rank() - 1);
        if (vocabSize <= 0 || vocabSize > Integer.MAX_VALUE || logits.length() > Integer.MAX_VALUE) {
            throw new IllegalArgumentException(LOOP + ": logits need a positive last-axis vocabulary that fits "
                    + "a Java array, got shape " + Arrays.toString(logits.shape()));
        }
        return (int) vocabSize;
    }

    /** Every element in C order with ONE device-to-host read ({@code toDoubleVector} follows the ordering). */
    private static double[] rowMajor(INDArray logits) {
        if (logits.ordering() == 'c') {
            return logits.toDoubleVector();
        }
        final INDArray dense = logits.dup('c');
        try {
            return dense.toDoubleVector();
        } finally {
            dense.close();
        }
    }

    @Override
    public String getName() {
        StringBuilder name = new StringBuilder("composite(");
        if (temperature != 1.0) {
            name.append("temp=").append(temperature);
        }
        if (topK > 0) {
            if (name.length() > 10) name.append(",");
            name.append("topK=").append(topK);
        }
        if (topP < 1.0) {
            if (name.length() > 10) name.append(",");
            name.append("topP=").append(topP);
        }
        name.append(")");
        return name.toString();
    }

    /**
     * Create a sampler with only temperature scaling.
     *
     * @param temperature the temperature value
     * @return temperature-only sampler
     */
    public static CompositeSampler withTemperature(double temperature) {
        return CompositeSampler.builder()
                .temperature(temperature)
                .build();
    }

    /**
     * Create a sampler with only top-K filtering.
     *
     * @param k number of top tokens to consider
     * @return top-K sampler
     */
    public static CompositeSampler withTopK(int k) {
        return CompositeSampler.builder()
                .topK(k)
                .build();
    }

    /**
     * Create a sampler with only top-P (nucleus) filtering.
     *
     * @param p cumulative probability threshold
     * @return top-P sampler
     */
    public static CompositeSampler withTopP(double p) {
        return CompositeSampler.builder()
                .topP(p)
                .build();
    }
}
