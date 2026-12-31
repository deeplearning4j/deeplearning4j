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

import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;


@NoArgsConstructor
public class DotProductAttentionV2 extends DynamicCustomOp {
    private boolean useCausalMask;
    private boolean training;
    private boolean useFlashAttention = true;  // Enable flash attention by default
    private double scaleFactor = 1.0;
    private double dropout = 0.0;
    private int kvCachePosition = 0;
    /**
     * Code format of the quantised (INT8-typed) key/value caches, the native {@code helpers::KVQuantFormat} id:
     * {@link KVCacheQuantize#FORMAT_INT8} (the default, which adds no argument), {@link KVCacheQuantize#FORMAT_FP8_E4M3},
     * {@link KVCacheQuantize#FORMAT_FP8_E5M2} or {@link KVCacheQuantize#FORMAT_INT4}. Carried to the native op as
     * I_ARG(1).
     */
    private int kvQuantFormat = KVCacheQuantize.FORMAT_INT8;
    /**
     * Optional sliding window size (0 = full attention). Carried to the native op as I_ARG(2).
     * When {@code windowSize > 0} and causal masking is enabled, query position {@code q} attends
     * keys {@code k} with {@code q - windowSize < k <= q} (at most {@code windowSize} keys).
     */
    private int windowSize = 0;
    /**
     * Round 185: Optional compact QSA sparse block size C (0 = disabled). Carried as native I_ARG(3).
     * When {@code sparseBlockSize > 0}, input 8 is an INT32 {@code [batch, seqQ, topKBlocks]} table
     * of sorted ascending selected block indices ({@code -2} at index 0 = dense causal).
     */
    private int sparseBlockSize = 0;

    private SDVariable queryMask;
    private SDVariable valueMask;
    private SDVariable attentionBias;
    private SDVariable keyCache;
    private SDVariable valueCache;

    /**
     * Create a dot product attention operation.
     *
     * @param queries Query tensor [batch, Tq, dim] or [batch, Tq, heads, dim] for flash attention
     * @param values Value tensor [batch, Tv, dim] or [batch, Tv, heads, dim]
     * @param keys Key tensor [batch, Tv, dim] or [batch, Tv, heads, dim], or null to use values
     * @param queryMask Query mask [batch, Tq] or null
     * @param valueMask Value mask [batch, Tv] or null
     * @param scaleFactor Scale factor for attention scores (0 = auto: 1/sqrt(dim))
     * @param dropoutProbability Dropout probability (0 = no dropout)
     * @param useCausalMask Whether to apply causal (lower triangular) mask
     * @param training Whether in training mode (affects dropout)
     */
    public DotProductAttentionV2(INDArray queries, INDArray values, INDArray keys, INDArray queryMask, INDArray valueMask,
                                 double scaleFactor, double dropoutProbability, boolean useCausalMask, boolean training) {
        super(wrapFilterNull(queries, values, keys, queryMask, valueMask), null);
        this.scaleFactor = scaleFactor;
        this.dropout = dropoutProbability;
        this.useCausalMask = useCausalMask;
        this.training = training;
        // T_ARG order: scale, dropout
        addTArgument(scaleFactor, dropoutProbability);
        // B_ARG order: useCausalMask, training, useFlashAttention
        addBArgument(useCausalMask, training, useFlashAttention);
    }

    /**
     * Create a dot product attention operation with attention bias.
     *
     * @param queries Query tensor [batch, Tq, dim] or [batch, Tq, heads, dim] for flash attention
     * @param values Value tensor [batch, Tv, dim] or [batch, Tv, heads, dim]
     * @param keys Key tensor [batch, Tv, dim] or [batch, Tv, heads, dim], or null to use values
     * @param queryMask Query mask [batch, Tq] or null
     * @param valueMask Value mask [batch, Tv] or null
     * @param attentionBias Attention bias [batch, heads, Tq, Tk] or broadcastable, added to scores before softmax
     * @param scaleFactor Scale factor for attention scores (0 = auto: 1/sqrt(dim))
     * @param dropoutProbability Dropout probability (0 = no dropout)
     * @param useCausalMask Whether to apply causal (lower triangular) mask
     * @param training Whether in training mode (affects dropout)
     */
    public DotProductAttentionV2(INDArray queries, INDArray values, INDArray keys, INDArray queryMask, INDArray valueMask,
                                 INDArray attentionBias, double scaleFactor, double dropoutProbability, 
                                 boolean useCausalMask, boolean training) {
        super(wrapFilterNull(queries, values, keys, queryMask, valueMask, attentionBias), null);
        this.scaleFactor = scaleFactor;
        this.dropout = dropoutProbability;
        this.useCausalMask = useCausalMask;
        this.training = training;
        // T_ARG order: scale, dropout
        addTArgument(scaleFactor, dropoutProbability);
        // B_ARG order: useCausalMask, training, useFlashAttention
        addBArgument(useCausalMask, training, useFlashAttention);
    }

    /**
     * INDArray constructor without the integer Args: the typed master constructor with {@code kvCachePosition = 0}
     * and {@link KVCacheQuantize#FORMAT_INT8}, which carries no integer argument.
     */
    public DotProductAttentionV2(INDArray queries, INDArray values, INDArray keys,
                                 INDArray queryMask, INDArray valueMask,
                                 INDArray keyCache, INDArray valueCache,
                                 INDArray cachePosition, INDArray attentionBias,
                                 double scaleFactor, double dropoutProbability,
                                 boolean useCausalMask, boolean training) {
        this(queries, values, keys, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias,
            scaleFactor, dropoutProbability, useCausalMask, training, 0, KVCacheQuantize.FORMAT_INT8);
    }

    /**
     * INDArray constructor with optional fused output gate (input 11): {@code output = attn_out * sigmoid(outputGate)}.
     */
    public DotProductAttentionV2(INDArray queries, INDArray values, INDArray keys,
                                 INDArray queryMask, INDArray valueMask,
                                 INDArray keyCache, INDArray valueCache,
                                 INDArray cachePosition, INDArray attentionBias,
                                 INDArray keyScaleCache, INDArray valueScaleCache,
                                 INDArray outputGate,
                                 double scaleFactor, double dropoutProbability,
                                 boolean useCausalMask, boolean training) {
        super(new INDArray[]{
                queries,
                values,
                keys == null ? values : keys,
                queryMask == null ? Nd4j.empty(queries.dataType()) : queryMask,
                valueMask == null ? Nd4j.empty(queries.dataType()) : valueMask,
                keyCache == null ? Nd4j.empty(queries.dataType()) : keyCache,
                valueCache == null ? Nd4j.empty(queries.dataType()) : valueCache,
                cachePosition == null ? Nd4j.empty(DataType.INT64) : cachePosition,
                attentionBias == null ? Nd4j.empty(queries.dataType()) : attentionBias,
                keyScaleCache == null ? Nd4j.empty(DataType.FLOAT) : keyScaleCache,
                valueScaleCache == null ? Nd4j.empty(DataType.FLOAT) : valueScaleCache,
                outputGate == null ? Nd4j.empty(queries.dataType()) : outputGate
        }, null);
        this.scaleFactor = scaleFactor;
        this.dropout = dropoutProbability;
        this.useCausalMask = useCausalMask;
        this.training = training;
        addTArgument(scaleFactor, dropoutProbability);
        addBArgument(useCausalMask, training, true);
    }

    /**
     * Master INDArray constructor used by codegen-generated NDNN methods.
     * Parameter order matches Kotlin DSL allParameters() declaration order:
     * Inputs: queries, values, keys, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias
     * Args: scaleFactor, dropoutProbability, useCausalMask, training, kvCachePosition, kvQuantFormat
     *
     * <p>The two integer Args are the native I_ARG(0) and I_ARG(1) of {@code dot_product_attention_v2}, in that
     * order. An op left at the defaults (position 0, INT8) carries no integer argument.</p>
     *
     * @param kvCachePosition legacy I_ARG(0): the native op never reads it (the cache write position is the
     *                        {@code cachePosition} input), keep it 0
     * @param kvQuantFormat   I_ARG(1): the code format of the INT8-stored key/value caches, a
     *                        {@link KVCacheQuantize} {@code FORMAT_*} id that {@link #setKvQuantFormat(int)} accepts
     *                        ({@link KVCacheQuantize#FORMAT_INT8}, the default, adds no argument)
     */
    public DotProductAttentionV2(INDArray queries, INDArray values, INDArray keys,
                                 INDArray queryMask, INDArray valueMask,
                                 INDArray keyCache, INDArray valueCache,
                                 INDArray cachePosition, INDArray attentionBias,
                                 double scaleFactor, double dropoutProbability,
                                 boolean useCausalMask, boolean training,
                                 int kvCachePosition, int kvQuantFormat) {
        super(wrapFilterNull(queries, values, keys, queryMask, valueMask,
            keyCache, valueCache, cachePosition, attentionBias), null);
        this.scaleFactor = scaleFactor;
        this.dropout = dropoutProbability;
        this.useCausalMask = useCausalMask;
        this.training = training;
        // T_ARG order: scale, dropout
        addTArgument(scaleFactor, dropoutProbability);
        // B_ARG order: useCausalMask, training, useFlashAttention
        addBArgument(useCausalMask, training, true);
        // I_ARG order: kvCachePosition, kvQuantFormat
        addKvArguments(kvCachePosition, kvQuantFormat);
    }

    /**
     * Create a dot product attention operation with KV cache support.
     */
    public DotProductAttentionV2(INDArray queries, INDArray values, INDArray keys,
                                 INDArray queryMask, INDArray valueMask,
                                 INDArray keyCache, INDArray valueCache, int kvCachePosition,
                                 double scaleFactor, boolean useCausalMask) {
        super(wrapFilterNull(queries, values, keys, queryMask, valueMask, keyCache, valueCache), null);
        this.scaleFactor = scaleFactor;
        this.dropout = 0.0;
        this.useCausalMask = useCausalMask;
        this.training = false;
        this.kvCachePosition = kvCachePosition;
        // T_ARG order: scale, dropout
        addTArgument(scaleFactor, 0.0);
        // B_ARG order: useCausalMask, training, useFlashAttention
        addBArgument(useCausalMask, false, true);
        // I_ARG order: kvCachePosition
        addIArgument(kvCachePosition);
    }

    /**
     * SameDiff constructor without the integer Args: the typed master constructor with {@code kvCachePosition = 0}
     * and {@link KVCacheQuantize#FORMAT_INT8}, which carries no integer argument.
     */
    public DotProductAttentionV2(SameDiff sd, SDVariable queries, SDVariable values, SDVariable keys,
                                 SDVariable queryMask, SDVariable valueMask,
                                 SDVariable keyCache, SDVariable valueCache,
                                 SDVariable cachePosition, SDVariable attentionBias,
                                 double scaleFactor, double dropoutProbability,
                                 boolean useCausalMask, boolean training) {
        this(sd, queries, values, keys, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias,
            scaleFactor, dropoutProbability, useCausalMask, training, 0, KVCacheQuantize.FORMAT_INT8);
    }

    /**
     * Master SameDiff constructor used by codegen-generated SDNN methods.
     * All codegen Signatures produce calls to this constructor with null for unused optional Inputs.
     *
     * Parameter order matches Kotlin DSL allParameters() declaration order:
     * Inputs: queries, values, keys, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias
     * Args: scaleFactor, dropoutProbability, useCausalMask, training, kvCachePosition, kvQuantFormat
     *
     * <p>The two integer Args are the native I_ARG(0) and I_ARG(1) of {@code dot_product_attention_v2}, in that
     * order. An op left at the defaults (position 0, INT8) carries no integer argument. The cache write position
     * itself is not an argument: it comes from the {@code cachePosition} input (input 7) at runtime.</p>
     *
     * @param kvCachePosition legacy I_ARG(0): the native op never reads it, keep it 0
     * @param kvQuantFormat   I_ARG(1): the code format of the INT8-stored key/value caches, a
     *                        {@link KVCacheQuantize} {@code FORMAT_*} id that {@link #setKvQuantFormat(int)} accepts
     *                        ({@link KVCacheQuantize#FORMAT_INT8}, the default, adds no argument)
     */
    public DotProductAttentionV2(SameDiff sd, SDVariable queries, SDVariable values, SDVariable keys,
                                 SDVariable queryMask, SDVariable valueMask,
                                 SDVariable keyCache, SDVariable valueCache,
                                 SDVariable cachePosition, SDVariable attentionBias,
                                 double scaleFactor, double dropoutProbability,
                                 boolean useCausalMask, boolean training,
                                 int kvCachePosition, int kvQuantFormat) {
        super(null, sd, buildInputs(sd, queries, values, keys,
            queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias), false);
        this.scaleFactor = scaleFactor;
        this.dropout = dropoutProbability;
        this.useCausalMask = useCausalMask;
        this.training = training;
        this.queryMask = queryMask;
        this.valueMask = valueMask;
        this.keyCache = keyCache;
        this.valueCache = valueCache;
        this.attentionBias = attentionBias;
        // T_ARG order: scale, dropout
        addTArgument(scaleFactor, dropoutProbability);
        // B_ARG order: useCausalMask, training, useFlashAttention
        addBArgument(useCausalMask, training, true);
        // I_ARG order: kvCachePosition, kvQuantFormat
        addKvArguments(kvCachePosition, kvQuantFormat);
    }

    /**
     * Carry the typed integer Args as the native I_ARG(0) and I_ARG(1): {@code kvCachePosition} (legacy, never
     * read natively) then {@code kvQuantFormat}. Natively an absent I_ARG(1) means INT8, so an op left at its
     * defaults (position 0, {@link KVCacheQuantize#FORMAT_INT8}) carries no integer argument at all, exactly as
     * before the format was an Arg. A non-zero position fills the legacy I_ARG(0) slot as the KV cache
     * constructor does, and the format goes through {@link #setKvQuantFormat(int)}, which pads the pair for a
     * non-INT8 format and rejects any format the native readers do not decode.
     */
    private void addKvArguments(int kvCachePosition, int kvQuantFormat) {
        this.kvCachePosition = kvCachePosition;
        if (kvCachePosition != 0) {
            addIArgument(kvCachePosition);
        }
        setKvQuantFormat(kvQuantFormat);
    }

    /**
     * Build the input array for the C++ op.
     * Handles all combinations: no cache, cache only, cache + bias.
     *
     * When KV cache is active (keyCache != null):
     *   Input order: queries(0), values(1), keys(2), queryMask(3), valueMask(4),
     *                keyCache(5), valueCache(6), cachePosition(7), attentionBias(8)
     *
     * When only attentionBias is provided (no KV cache):
     *   Input order: queries(0), values(1), keys(2), queryMask(3), valueMask(4), attentionBias(5)
     *
     * When neither cache nor bias:
     *   Input order: queries(0), values(1), keys(2), queryMask(3), valueMask(4)
     */
    private static SDVariable[] buildInputs(SameDiff sd,
                                            SDVariable queries, SDVariable values, SDVariable keys,
                                            SDVariable queryMask, SDVariable valueMask,
                                            SDVariable keyCache, SDVariable valueCache,
                                            SDVariable cachePosition, SDVariable attentionBias) {
        List<SDVariable> inputs = new ArrayList<>();
        inputs.add(queries);
        inputs.add(values);
        inputs.add(keys == null ? values : keys);
        inputs.add(queryMask == null ? sd.constant(Nd4j.empty(queries.dataType())) : queryMask);
        inputs.add(valueMask == null ? sd.constant(Nd4j.empty(queries.dataType())) : valueMask);

        if (keyCache != null || valueCache != null) {
            // KV cache path: inputs 5-7 are cache, input 8 is bias
            inputs.add(keyCache != null ? keyCache : sd.constant(Nd4j.empty(queries.dataType())));
            inputs.add(valueCache != null ? valueCache : sd.constant(Nd4j.empty(queries.dataType())));
            inputs.add(cachePosition != null ? cachePosition : sd.constant(Nd4j.empty(DataType.INT64)));
            inputs.add(attentionBias != null ? attentionBias : sd.constant(Nd4j.empty(queries.dataType())));
        } else if (attentionBias != null) {
            // Bias-only path: input 5 is bias (no cache)
            inputs.add(attentionBias);
        }
        // else: no cache, no bias — just Q/V/K/masks

        return inputs.toArray(new SDVariable[0]);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        // B_ARG order: useCausalMask, training, useFlashAttention
        if(bArguments.size() > 0)
            this.useCausalMask = bArguments.get(0);

        if(bArguments.size() > 1)
            this.training = bArguments.get(1);

        if(bArguments.size() > 2)
            this.useFlashAttention = bArguments.get(2);

        // T_ARG order: scale, dropout
        if(tArguments.size() > 0)
            this.scaleFactor = tArguments.get(0);

        if(tArguments.size() > 1)
            this.dropout = tArguments.get(1);

        // I_ARG order: kvCachePosition, kvQuantFormat (the typed Args of the constructors; an absent slot keeps the
        // default: position 0, INT8)
        if(iArguments.size() > 0)
            this.kvCachePosition = iArguments.get(0).intValue();

        // The native op reads I_ARG(1) as a 64-bit integer. One past the int range names no format, so it is rejected
        // (ArithmeticException) instead of wrapping to one that does: 2^32 + 1 would otherwise read as FP8_E4M3.
        if(iArguments.size() > 1)
            this.kvQuantFormat = Math.toIntExact(iArguments.get(1));

        if(iArguments.size() > 2)
            this.windowSize = Math.toIntExact(iArguments.get(2));

        if(iArguments.size() > 3)
            this.sparseBlockSize = Math.toIntExact(iArguments.get(3));
    }

    @Override
    public void configureWithSameDiff(SameDiff sameDiff) {
        super.configureWithSameDiff(sameDiff);
        if(args().length > 3)
            this.queryMask = arg(3);

        if(args().length > 4)
            this.valueMask = arg(4);

        // Input 5 can be either attentionBias or keyCache depending on context.
        // The C++ code distinguishes by checking if input 6 is present:
        // - If only input 5 is present and looks like bias shape, it's attentionBias
        // - If both input 5 and 6 are present, they are keyCache and valueCache
        if(args().length > 5) {
            if(args().length > 6) {
                // Both 5 and 6 present -> keyCache and valueCache
                this.keyCache = arg(5);
                this.valueCache = arg(6);
                // KV cache path: input 7 is the cache position, input 8 the attention bias.
                if(args().length > 8)
                    this.attentionBias = arg(8);
            } else {
                // Only 5 present -> attentionBias
                this.attentionBias = arg(5);
            }
        }
    }

    @Override
    public String opName() {
        return "dot_product_attention_v2";
    }

    /**
     * @return whether native built-in causal masking is enabled on this attention op (B_ARG(0))
     */
    public boolean isUseCausalMask() {
        return useCausalMask;
    }

    /**
     * Enable or disable native built-in causal masking on this attention op (B_ARG(0)).
     * Used by {@code GenerationPipeline} when a decoder's {@code _causal_mask} placeholder is
     * consumed solely as {@code attentionBias} by {@code dot_product_attention_v2} ops so the
     * op can apply exact causal bounds via {@code cachePosition + q} without materializing a
     * dense {@code [1, 1, seqQ, maxKvLen]} mask tensor.
     *
     * @param useCausalMask whether built-in causal masking should be active
     * @return this op
     */
    public DotProductAttentionV2 setUseCausalMask(boolean useCausalMask) {
        this.useCausalMask = useCausalMask;
        // B_ARG order: useCausalMask, training, useFlashAttention
        if (bArguments.isEmpty()) {
            bArguments.add(useCausalMask);
            bArguments.add(this.training);
            bArguments.add(true);
        } else {
            bArguments.set(0, useCausalMask);
        }
        return this;
    }

    /**
     * @return the code format of the quantised key/value caches, a {@link KVCacheQuantize} {@code FORMAT_*} id
     */
    public int getKvQuantFormat() {
        return kvQuantFormat;
    }

    /**
     * Declare which codes the quantised key/value caches hold, so the op writes and reads them in that format.
     * The caches are INT8-typed whatever their codes (inputs 5/6; row-inline scales or the separate scale inputs
     * 9/10): {@link KVCacheQuantize#FORMAT_INT8} (the default) holds symmetric INT8 codes and
     * {@link KVCacheQuantize#FORMAT_FP8_E4M3} / {@link KVCacheQuantize#FORMAT_FP8_E5M2} hold the FP8 bytes that
     * {@link KVCacheQuantize} writes for the same format, and {@link KVCacheQuantize#FORMAT_INT4} holds two codes
     * per byte (element {@code 2j} in the low and {@code 2j + 1} in the high nibble of byte {@code j}) in the
     * compact {@code ceil(headDim / 2)}-byte row, {@link KVCacheQuantize#rowCodeBytes(int, long)}: an odd
     * {@code headDim} leaves the last byte's high nibble at the zero code and nothing pads the row. The row's
     * float32 scale follows its code bytes (row-inline, rows
     * {@link KVCacheQuantize#quantizedRowWidth(int, long, boolean)} bytes wide) or sits in the separate scale
     * input. The format has to be the one the caches were quantised with; the native op never infers it from
     * the cache dtype.
     *
     * <p>The current keys and values may be a window of {@code W >= 1} rows, {@code [batch, W, kvHeads, headDim]}:
     * the single token of a decode step is {@code W = 1}, a speculative verify window is {@code K + 1}. Row
     * {@code w} is quantised in place at cache position {@code cachePosition + w} (bit-exact with
     * {@code kv_cache_quantize} in the same format; a row outside the cache is skipped, as in the float cache
     * write), and query row {@code w} attends the history {@code [0, cachePosition)} and the window rows up to its
     * own position (the in-window causal mask, when the causal mask is on) in the same one fused call, reading
     * every other row of the window as the quantised codes just written, so a {@code W}-row call yields the rows
     * of {@code W} chained single-token calls. The position comes from the device-side {@code cachePosition}
     * input, so the call is capture/replay safe.</p>
     *
     * <p>It travels as I_ARG(1); I_ARG(0) is the legacy {@code kvCachePosition} the native op does not read, so
     * an op that has none yet gets that slot filled with its {@code kvCachePosition}. An op left at INT8 keeps
     * its arguments exactly as they were.</p>
     *
     * @param kvQuantFormat {@link KVCacheQuantize#FORMAT_INT8}, {@link KVCacheQuantize#FORMAT_FP8_E4M3},
     *                      {@link KVCacheQuantize#FORMAT_FP8_E5M2} or {@link KVCacheQuantize#FORMAT_INT4}
     * @return this op
     * @throws IllegalArgumentException for any other format (the native readers decode no other code)
     */
    public DotProductAttentionV2 setKvQuantFormat(int kvQuantFormat) {
        if (kvQuantFormat != KVCacheQuantize.FORMAT_INT8 && kvQuantFormat != KVCacheQuantize.FORMAT_FP8_E4M3
                && kvQuantFormat != KVCacheQuantize.FORMAT_FP8_E5M2 && kvQuantFormat != KVCacheQuantize.FORMAT_INT4) {
            throw new IllegalArgumentException("dot_product_attention_v2 reads quantised KV caches as INT8 ("
                    + KVCacheQuantize.FORMAT_INT8 + "), FP8_E4M3 (" + KVCacheQuantize.FORMAT_FP8_E4M3
                    + "), FP8_E5M2 (" + KVCacheQuantize.FORMAT_FP8_E5M2 + ") or INT4 ("
                    + KVCacheQuantize.FORMAT_INT4 + "), got KV quantization format " + kvQuantFormat);
        }
        this.kvQuantFormat = kvQuantFormat;
        // I_ARG order: kvCachePosition, kvQuantFormat. Natively an absent I_ARG(1) means INT8.
        if (kvQuantFormat != KVCacheQuantize.FORMAT_INT8 || iArguments.size() > 1) {
            while (iArguments.size() < 2) {
                iArguments.add((long) kvCachePosition);
            }
            iArguments.set(1, (long) kvQuantFormat);
        }
        return this;
    }

    /**
     * Sliding window size carried as native I_ARG(2). {@code 0} (the default) disables sliding
     * window masking and attends the full prefix.
     */
    public int getWindowSize() {
        return windowSize;
    }

    /**
     * Set the native sliding window size (I_ARG(2)). Values {@code <= 0} disable window masking
     * (negative values are rejected). When {@code windowSize > 0}, I_ARG(0) and I_ARG(1) are padded
     * with {@code kvCachePosition} and {@code kvQuantFormat} if not yet populated so I_ARG(2) lands
     * at the exact index expected by native {@code dot_product_attention_v2}. An op left at
     * {@code windowSize == 0} keeps its integer arguments unchanged.
     *
     * @param windowSize sliding window width ({@code >= 0}, {@code 0} = full attention)
     * @return this op
     * @throws IllegalArgumentException if {@code windowSize < 0}
     */
    public DotProductAttentionV2 setWindowSize(int windowSize) {
        if (windowSize < 0) {
            throw new IllegalArgumentException(
                    "dot_product_attention_v2 sliding window size must be >= 0, got " + windowSize);
        }
        this.windowSize = windowSize;
        if (windowSize > 0 || iArguments.size() > 2) {
            if (iArguments.isEmpty()) {
                iArguments.add((long) kvCachePosition);
            }
            if (iArguments.size() < 2) {
                iArguments.add((long) kvQuantFormat);
            }
            if (iArguments.size() < 3) {
                iArguments.add((long) windowSize);
            } else {
                iArguments.set(2, (long) windowSize);
            }
        }
        return this;
    }

    /** Round 185: Compact QSA sparse block size carried as native I_ARG(3) (0 = disabled). */
    public int getSparseBlockSize() {
        return sparseBlockSize;
    }

    /**
     * Round 185: Set the native compact QSA sparse block size (I_ARG(3)). When {@code > 0},
     * input 8 is interpreted as INT32 {@code [batch, seqQ, topKBlocks]} sorted ascending block indices.
     */
    public DotProductAttentionV2 setSparseBlockSize(int sparseBlockSize) {
        if (sparseBlockSize < 0 || sparseBlockSize > 256) {
            throw new IllegalArgumentException(
                    "dot_product_attention_v2 sparse block size must be in [0, 256], got " + sparseBlockSize);
        }
        this.sparseBlockSize = sparseBlockSize;
        if (sparseBlockSize > 0 || iArguments.size() > 3) {
            if (iArguments.isEmpty()) {
                iArguments.add((long) kvCachePosition);
            }
            if (iArguments.size() < 2) {
                iArguments.add((long) kvQuantFormat);
            }
            if (iArguments.size() < 3) {
                iArguments.add((long) windowSize);
            }
            if (iArguments.size() < 4) {
                iArguments.add((long) sparseBlockSize);
            } else {
                iArguments.set(3, (long) sparseBlockSize);
            }
        }
        return this;
    }

    /**
     * KV cache mode (cache_position input 7 wired): the key/value caches (5/6) and the V2 scale
     * caches (9/10) are written in place. Below width 8, input 5 is a plain attention bias.
     */
    @Override
    public boolean writesInputInPlace(int index, int wiredInputs) {
        return wiredInputs >= 8 && index < wiredInputs
                && (index == 5 || index == 6 || index == 9 || index == 10);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradient) {
        // Forward outputs: [attentionOutput, attentionWeights, attentionLogits, dropoutMask?]
        SDVariable[] outs = outputVariables();
        SDVariable[] args = args();
        // The additive bias is differentiated on the no-cache layout (bias = input 5) when it is a
        // floating-point, non-constant variable. Constants never receive gradients (see
        // DifferentialFunction.diff), so passing them to the bp would only add work.
        SDVariable bias = args.length == 6 ? args[5] : null;
        boolean differentiateBias = bias != null && bias.dataType().isFPType()
                && bias.getVariableType() != VariableType.CONSTANT;
        // BP inputs order: queries, values, keys, eps, queryMask, valueMask,
        //                  attentionScoresOut, attentionScoreWeights, attentionScoresLogits, dropoutMask,
        //                  attentionBias (optional), scaleFactor, dropout, useCausalMask, training
        SDVariable[] bpOut = new DotProductAttentionV2Bp(sameDiff,
                arg(0),                              // queries
                arg(1),                              // values
                arg(2),                              // keys
                gradient.get(0),                     // eps (gradient from upstream)
                queryMask,                           // queryMask
                valueMask,                           // valueMask
                outs[0],                             // attentionScoresOut (attention output)
                outs[1],                             // attentionScoreWeights (after softmax)
                outs[2],                             // attentionScoresLogits (before softmax)
                dropout > 0.0 ? outs[3] : null,      // dropoutMask
                differentiateBias ? bias : null,     // attentionBias -> bp output 3 = dL/dBias
                scaleFactor,
                dropout,
                useCausalMask,
                training,
                windowSize).outputVariables();
        // Gradients are positional over args(): q(0), v(1), k(2) <- bp outputs dq, dv, dk.
        if (!differentiateBias) {
            return Arrays.asList(bpOut[0], bpOut[1], bpOut[2]);
        }
        // Masks (inputs 3, 4) are not differentiable: zero gradients; the bias (input 5) gets dL/dBias.
        List<SDVariable> grads = new ArrayList<>(args.length);
        grads.add(bpOut[0]);
        grads.add(bpOut[1]);
        grads.add(bpOut[2]);
        grads.add(sameDiff.zerosLike(args[3]));
        grads.add(sameDiff.zerosLike(args[4]));
        grads.add(bpOut[3]);
        return grads;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && dataTypes.size() >= 3,
                "Expected at least 3 input datatypes (queries, values, keys), got %s", dataTypes);

        DataType first = dataTypes.get(0);
        DataType second = dataTypes.get(1);
        DataType third = dataTypes.get(2);

        Preconditions.checkState(first != null && first.isFPType(),
                "Query datatype must be floating point, got %s", first);
        Preconditions.checkState(second != null && second.isFPType(),
                "Value datatype must be floating point, got %s", second);
        Preconditions.checkState(third != null && third.isFPType(),
                "Key datatype must be floating point, got %s", third);
        // Auto-promote to the join (ADR-0166, DataType.resultType) of Q/K/V dtypes when they
        // differ (e.g. FusedRoPE promotes Q/K to FLOAT while V stays HALF). Mirrors how
        // MmulHelper handles mixed dtypes via DataTypeUtils::pickPairwiseResultType/resultType.
        DataType outputType = first.resultType(second).resultType(third);

        // Optional mask/bias/cache inputs may be BOOL/INT in imported graphs.
        // Runtime op handles casting/validation for optional inputs.
        if (dropout > 0)
            return Arrays.asList(outputType, outputType, outputType, outputType);

        return Arrays.asList(outputType, outputType, outputType);


    }

    @Override
    public int getNumOutputs() {
        return dropout > 0 ? 4 : 3;

    }
}
