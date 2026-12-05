/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import lombok.Getter;
import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

/**
 * The processed probability rows of the {@link TokenSample} pipeline (ADR-0188).
 *
 * Runs token_sample's own distribution stages — temperature scaling -&gt; top-K with ties kept -&gt;
 * softmax -&gt; top-P with ties kept — and stores, per row, the kept weights renormalized over the
 * kept tokens; a masked column weighs exactly 0. Sampling a token by inverse CDF over this row
 * with a uniform in [0,1) is exactly what token_sample's draw does, which is why
 * {@code speculative_verify}'s target rows and a stochastic drafter's rows are these rows. A row
 * that keeps nothing stores all zeros. Greedy parameters (temperature &lt;= 0, topK &lt;= 0 and
 * topP &lt;= 0) store the one-hot of the greedy argmax (lowest index wins ties).
 *
 * Inputs:
 *   0: logits [batch, vocabSize], [vocabSize], or [batch, seqLen, vocabSize] — float; for rank 3
 *      the rows are the last sequence position
 *   1: optional token mask ({@link #withTokenMask}), the same INT32 packed allow-bits layout
 *      every sampler op takes
 *
 * Output:
 *   0: probabilities FLOAT32 [rows, vocabSize], C order
 *
 * Float args:
 *   0: temperature (default: 0.0)
 *   1: topP nucleus threshold (default: 0.0 = disabled)
 *
 * Int args:
 *   0: topK (default: 0 = disabled)
 *   1..: optional decode-policy tail {@code [minNewTokens, generatedOffset, stopCount, stopIds...]}
 *        ({@link #withStopTokenSuppression}): while its gate is open the stop ids are masked before
 *        the distribution is computed. The op's input is never written.
 */
@NoArgsConstructor
public class TokenSampleProbabilities extends DynamicCustomOp {

    /** Int args the op itself takes before the optional decode-policy tail: topK. */
    public static final int BASE_IARGS = 1;

    @Getter private double temperature = 0.0;
    @Getter private double topP = 0.0;
    @Getter private int topK = 0;

    /**
     * Greedy one-hot distribution.
     */
    public TokenSampleProbabilities(INDArray logits) {
        this(logits, 0.0, 0, 0.0);
    }

    /**
     * Full distribution parameters.
     */
    public TokenSampleProbabilities(INDArray logits, double temperature, int topK, double topP) {
        super(new INDArray[]{logits}, null);
        this.temperature = temperature;
        this.topK = topK;
        this.topP = topP;
        addTArgument(temperature, topP);
        addIArgument((long) topK);
    }

    /**
     * Full distribution parameters with the optional token mask as input 1.
     */
    public TokenSampleProbabilities(INDArray logits, INDArray tokenMask, double temperature, int topK, double topP) {
        // A null tokenMask is the unmasked one-input form (the generated NDNN passes null when it is absent).
        super(tokenMask == null ? new INDArray[]{logits} : new INDArray[]{logits, tokenMask}, null);
        this.temperature = temperature;
        this.topK = topK;
        this.topP = topP;
        addTArgument(temperature, topP);
        addIArgument((long) topK);
    }

    /**
     * SameDiff constructor — greedy.
     */
    public TokenSampleProbabilities(SameDiff sameDiff, SDVariable logits) {
        this(sameDiff, logits, 0.0, 0, 0.0);
    }

    /**
     * SameDiff constructor — full parameters.
     */
    public TokenSampleProbabilities(SameDiff sameDiff, SDVariable logits, double temperature, int topK, double topP) {
        super(null, sameDiff, new SDVariable[]{logits}, false);
        this.temperature = temperature;
        this.topK = topK;
        this.topP = topP;
        addTArgument(temperature, topP);
        addIArgument((long) topK);
    }

    /**
     * SameDiff constructor with the optional token mask as input 1 (INT32 {@code [W]} or
     * {@code [rows, W]} packed allow-bits, see {@link #withTokenMask}).
     */
    public TokenSampleProbabilities(SameDiff sameDiff, SDVariable logits, SDVariable tokenMask,
                                    double temperature, int topK, double topP) {
        // A null tokenMask is the unmasked one-input form (the generated SDNN passes null when it is absent).
        super(null, sameDiff, tokenMask == null ? new SDVariable[]{logits} : new SDVariable[]{logits, tokenMask},
                false);
        this.temperature = temperature;
        this.topK = topK;
        this.topP = topP;
        addTArgument(temperature, topP);
        addIArgument((long) topK);
    }

    /**
     * Attach the native min-new-tokens stop-token suppression (the decode-policy Int-args tail)
     * to this op: while {@code generatedTokenOffset < minNewTokens} and {@code stopTokenIds} is
     * non-empty, every stop id in {@code [0, vocabSize)} is masked before the distribution is
     * computed. Ids outside that range are ignored, exactly like the native loop. Call once,
     * right after construction.
     *
     * @param minNewTokens         the min-new-tokens floor ({@code >= 0}; 0 disables)
     * @param generatedTokenOffset tokens generated so far ({@code >= 0})
     * @param stopTokenIds         stop / EOS ids to suppress
     * @return this op
     */
    public TokenSampleProbabilities withStopTokenSuppression(int minNewTokens, int generatedTokenOffset,
                                                             long... stopTokenIds) {
        TokenSample.appendStopTokenSuppression(this, BASE_IARGS, minNewTokens, generatedTokenOffset, stopTokenIds);
        return this;
    }

    /**
     * Attach the optional token mask (input 1): an INT32 packed allow-bitmask of
     * {@code ceil(vocabSize / 32)} words, shape {@code [W]} (shared by every row) or
     * {@code [rows, W]}. Bit {@code (mask[v >> 5] >>> (v & 31)) & 1} set = token {@code v} allowed;
     * a cleared token weighs exactly 0 in the stored distribution. Call once, after construction.
     *
     * @param tokenMask INT32 rank-1 or rank-2 bitmask (see {@link TokenSample#packTokenMask})
     * @return this op
     */
    public TokenSampleProbabilities withTokenMask(INDArray tokenMask) {
        TokenSample.appendTokenMask(this, 1, tokenMask);
        return this;
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (tArguments.size() > 0) this.temperature = tArguments.get(0);
        if (tArguments.size() > 1) this.topP = tArguments.get(1);
        if (iArguments.size() > 0) this.topK = iArguments.get(0).intValue();
    }

    @Override
    public String opName() {
        return "token_sample_probabilities";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Collections.singletonList(DataType.FLOAT);
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }
}
