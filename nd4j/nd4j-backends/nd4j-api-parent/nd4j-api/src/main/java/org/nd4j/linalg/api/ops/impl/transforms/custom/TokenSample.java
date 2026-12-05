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
 * Token sampling for LLM inference.
 *
 * Full sampling pipeline in a single native call:
 *   temperature scaling -&gt; top-K filtering -&gt; softmax -&gt; top-P filtering -&gt; sample/argmax
 *
 * For greedy decoding (temperature=0 or no top-k/top-p), performs GPU-side argmax
 * with shared-memory reduction — avoids transferring the full logits tensor to host.
 *
 * Inputs:
 *   0: logits [batch, vocabSize] or [vocabSize]
 *   1: optional token mask ({@link #withTokenMask}): INT32 packed allow-bits [ceil(V/32)] or
 *      [batch, ceil(V/32)]; a cleared token is masked inside the sampling kernel
 *
 * Output:
 *   0: token indices INT64 [batch] or scalar
 *
 * Float args:
 *   0: temperature (default: 0.0 = greedy/argmax)
 *   1: topP nucleus threshold (default: 0.0 = disabled)
 *
 * Int args:
 *   0: topK (default: 0 = disabled)
 *   1: seed (a positive seed fixes the draw; otherwise it comes from the generator of the
 *      execution context and advances it, so a graph seeded through {@code Nd4j.getRandom().setSeed}
 *      reproduces it; default: 0)
 *   2..: optional decode-policy tail {@code [minNewTokens, generatedOffset, stopCount, stopIds...]}
 *        ({@link #withStopTokenSuppression}): while {@code generatedOffset < minNewTokens} the stop
 *        ids in {@code [0, vocabSize)} are masked (-inf for FLOAT/DOUBLE, the finite dtype minimum
 *        for HALF/BFLOAT16) before sampling - the first stage of the native decode pipeline. The
 *        op's input is never written.
 *
 * Adam Gibson
 */
@NoArgsConstructor
public class TokenSample extends DynamicCustomOp {

    /** Int args the op itself takes before the optional decode-policy tail: topK, seed. */
    public static final int BASE_IARGS = 2;

    @Getter private double temperature = 0.0;
    @Getter private double topP = 0.0;
    @Getter private int topK = 0;
    @Getter private long seed = 0;

    /**
     * Greedy sampling (argmax).
     */
    public TokenSample(INDArray logits) {
        this(logits, 0.0, 0, 0.0, 0);
    }

    /**
     * Full sampling with all parameters.
     */
    public TokenSample(INDArray logits, double temperature, int topK, double topP, long seed) {
        super(new INDArray[]{logits}, null);
        this.temperature = temperature;
        this.topK = topK;
        this.topP = topP;
        this.seed = seed;
        addTArgument(temperature, topP);
        addIArgument((long) topK, seed);
    }

    /**
     * SameDiff constructor — greedy.
     */
    public TokenSample(SameDiff sameDiff, SDVariable logits) {
        this(sameDiff, logits, 0.0, 0, 0.0, 0);
    }

    /**
     * SameDiff constructor — full parameters.
     */
    public TokenSample(SameDiff sameDiff, SDVariable logits, double temperature, int topK, double topP, long seed) {
        super(null, sameDiff, new SDVariable[]{logits}, false);
        this.temperature = temperature;
        this.topK = topK;
        this.topP = topP;
        this.seed = seed;
        addTArgument(temperature, topP);
        addIArgument((long) topK, seed);
    }

    /**
     * SameDiff constructor with the optional token mask as input 1 (INT32 {@code [W]} or
     * {@code [rows, W]} packed allow-bits, see {@link #withTokenMask}).
     */
    public TokenSample(SameDiff sameDiff, SDVariable logits, SDVariable tokenMask,
                       double temperature, int topK, double topP, long seed) {
        super(null, sameDiff, new SDVariable[]{logits, tokenMask}, false);
        this.temperature = temperature;
        this.topK = topK;
        this.topP = topP;
        this.seed = seed;
        addTArgument(temperature, topP);
        addIArgument((long) topK, seed);
    }

    /**
     * Attach the native min-new-tokens stop-token suppression (the decode-policy Int-args tail)
     * to this op: while {@code generatedTokenOffset < minNewTokens} and {@code stopTokenIds} is
     * non-empty, every stop id in {@code [0, vocabSize)} is masked before the pick. Ids outside
     * that range are ignored, exactly like the native loop. Call once, right after construction.
     *
     * @param minNewTokens         the min-new-tokens floor ({@code >= 0}; 0 disables)
     * @param generatedTokenOffset tokens generated so far ({@code >= 0})
     * @param stopTokenIds         stop / EOS ids to suppress
     * @return this op
     */
    public TokenSample withStopTokenSuppression(int minNewTokens, int generatedTokenOffset, long... stopTokenIds) {
        appendStopTokenSuppression(this, BASE_IARGS, minNewTokens, generatedTokenOffset, stopTokenIds);
        return this;
    }

    /**
     * Attach the optional token mask (input 1): an INT32 packed allow-bitmask of
     * {@code ceil(vocabSize / 32)} words, shape {@code [W]} (shared by every row) or
     * {@code [rows, W]}. Bit {@code (mask[v >> 5] >>> (v & 31)) & 1} set = token {@code v} allowed;
     * a cleared token reads as the dtype mask sentinel (-inf FLOAT/DOUBLE, the finite dtype minimum
     * HALF/BFLOAT16) inside the sampling kernel, so the pick equals sampling a masked copy and an
     * all-masked row returns {@code vocabSize}. The mask is uploaded once by the caller and the
     * logits never leave the device. Call once, after construction.
     *
     * @param tokenMask INT32 rank-1 or rank-2 bitmask (see {@link #packTokenMask})
     * @return this op
     */
    public TokenSample withTokenMask(INDArray tokenMask) {
        appendTokenMask(this, 1, tokenMask);
        return this;
    }

    /** Words per mask row for {@code vocabSize} tokens: {@code ceil(vocabSize / 32)}. */
    public static int tokenMaskWords(long vocabSize) {
        if (vocabSize < 0 || (vocabSize + 31) / 32 > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("vocabSize out of range: " + vocabSize);
        }
        return (int) ((vocabSize + 31) / 32);
    }

    /**
     * Pack allowed token ids into the token-mask words: every id in {@code [0, vocabSize)} sets its
     * bit; ids outside that range are ignored.
     */
    public static int[] packTokenMask(long vocabSize, int... allowedIds) {
        final int[] words = new int[tokenMaskWords(vocabSize)];
        if (allowedIds != null) {
            for (int id : allowedIds) {
                if (id >= 0 && id < vocabSize) words[id >>> 5] |= 1 << (id & 31);
            }
        }
        return words;
    }

    /** Whether token {@code id} is allowed by packed mask {@code words}. */
    public static boolean tokenMaskAllows(int[] words, int id) {
        return id >= 0 && (id >>> 5) < words.length && ((words[id >>> 5] >>> (id & 31)) & 1) != 0;
    }

    /**
     * Append the optional token-mask input that every native sampler op ({@code token_sample} and
     * the filters {@code sampling_penalties}, {@code typical_p_filter}, {@code xtc_filter}) accepts
     * right after its {@code baseInputs} inputs.
     *
     * @throws IllegalStateException    when {@code op} does not hold exactly its base inputs
     * @throws IllegalArgumentException when the mask is null, not INT32, or not rank 1/2
     */
    public static void appendTokenMask(DynamicCustomOp op, int baseInputs, INDArray tokenMask) {
        if (op.numInputArguments() != baseInputs) {
            throw new IllegalStateException(op.opName() + ": the token mask follows the op's " + baseInputs
                    + " inputs, but the op holds " + op.numInputArguments());
        }
        if (tokenMask == null || tokenMask.dataType() != DataType.INT32
                || tokenMask.rank() < 1 || tokenMask.rank() > 2) {
            throw new IllegalArgumentException(op.opName() + ": the token mask must be an INT32 [W] or [rows, W] "
                    + "bitmask, got " + (tokenMask == null ? "null"
                    : tokenMask.dataType() + " rank " + tokenMask.rank()));
        }
        op.addInputArgument(tokenMask);
    }

    /**
     * Append the decode-policy Int-args tail {@code [minNewTokens, generatedTokenOffset,
     * stopCount, stopIds...]} that every native sampler op ({@code sampling_penalties},
     * {@code typical_p_filter}, {@code xtc_filter}, {@code token_sample}) accepts after its own
     * {@code baseIArgs} Int args ({@code helpers::parseTokenSamplePolicyTail}).
     *
     * @throws IllegalStateException    when {@code op} does not hold exactly its base Int args
     *                                  (the tail is positional and may be attached once)
     * @throws IllegalArgumentException when {@code minNewTokens} or {@code generatedTokenOffset}
     *                                  is negative
     */
    public static void appendStopTokenSuppression(DynamicCustomOp op, int baseIArgs, int minNewTokens,
                                                  int generatedTokenOffset, long[] stopTokenIds) {
        if (op.numIArguments() != baseIArgs) {
            throw new IllegalStateException(op.opName() + ": the stop-token suppression tail follows the op's "
                    + baseIArgs + " Int args, but the op holds " + op.numIArguments());
        }
        if (minNewTokens < 0 || generatedTokenOffset < 0) {
            throw new IllegalArgumentException(op.opName() + ": minNewTokens and generatedTokenOffset must be >= 0, got "
                    + minNewTokens + " and " + generatedTokenOffset);
        }
        final long[] ids = stopTokenIds != null ? stopTokenIds : new long[0];
        final long[] tail = new long[3 + ids.length];
        tail[0] = minNewTokens;
        tail[1] = generatedTokenOffset;
        tail[2] = ids.length;
        System.arraycopy(ids, 0, tail, 3, ids.length);
        op.addIArgument(tail);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (tArguments.size() > 0) this.temperature = tArguments.get(0);
        if (tArguments.size() > 1) this.topP = tArguments.get(1);
        if (iArguments.size() > 0) this.topK = iArguments.get(0).intValue();
        if (iArguments.size() > 1) this.seed = iArguments.get(1);
    }

    @Override
    public String opName() {
        return "token_sample";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Collections.singletonList(DataType.INT64);
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }
}
