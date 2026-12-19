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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * ONNX MultiHeadAttention operation.
 * 
 * Takes pre-projected Q, K, V tensors (already projected, unlike MultiHeadDotProductAttention
 * which requires weight matrices).
 * 
 * Compatible with Microsoft's ONNX MultiHeadAttention operator.
 *
 * @author Adam Gibson
 */
@NoArgsConstructor
public class OnnxMultiHeadAttention extends DynamicCustomOp {
    private int numHeads;
    private boolean useCausalMask;
    private double scale;
    private int numOutputs = 3;
    private int ropeType = 0;

    /**
     * SameDiff constructor for ONNX MultiHeadAttention.
     *
     * @param sd           SameDiff instance
     * @param query        Query tensor [batch, seqQ, hidden]
     * @param key          Key tensor [batch, seqKV, hidden]
     * @param value        Value tensor [batch, seqKV, hidden]
     * @param attnBias     Optional attention bias [batch, numHeads, seqQ, seqKV] or null
     * @param pastKey      Optional past key [batch, numHeads, pastSeq, headDim] or null
     * @param pastValue    Optional past value [batch, numHeads, pastSeq, headDim] or null
     * @param numHeads     Number of attention heads
     * @param scale        Scale factor (0 = auto compute 1/sqrt(headDim))
     * @param useCausalMask Whether to apply causal masking
     */
    public OnnxMultiHeadAttention(SameDiff sd, SDVariable query, SDVariable key, SDVariable value,
                                   SDVariable attnBias, SDVariable pastKey, SDVariable pastValue,
                                   int numHeads, double scale, boolean useCausalMask) {
        this(sd, query, key, value, attnBias, pastKey, pastValue, numHeads, scale, useCausalMask, 3);
    }

    /**
     * SameDiff constructor with explicit output count.
     * Use 1 when ONNX optional present_key/present_value outputs are empty.
     */
    public OnnxMultiHeadAttention(SameDiff sd, SDVariable query, SDVariable key, SDVariable value,
                                  SDVariable attnBias, SDVariable pastKey, SDVariable pastValue,
                                  int numHeads, double scale, boolean useCausalMask, int numOutputs) {
        super(null, sd, buildInputs(sd, query, key, value, attnBias, pastKey, pastValue, null), false);
        this.numHeads = numHeads;
        this.scale = scale;
        this.useCausalMask = useCausalMask;
        Preconditions.checkArgument(numOutputs >= 1 && numOutputs <= 3,
                "numOutputs must be in [1, 3], got %s", numOutputs);
        this.numOutputs = numOutputs;
        addIArgument(numHeads);
        addIArgument(useCausalMask ? 1 : 0);
        addTArgument(scale);
    }

    /**
     * SameDiff constructor with cache_position (codegen-compatible, defaults numOutputs=3).
     */
    public OnnxMultiHeadAttention(SameDiff sd, SDVariable query, SDVariable key, SDVariable value,
                                  SDVariable attnBias, SDVariable pastKey, SDVariable pastValue,
                                  SDVariable cachePosition,
                                  int numHeads, double scale, boolean useCausalMask) {
        this(sd, query, key, value, attnBias, pastKey, pastValue, cachePosition, numHeads, scale, useCausalMask, 3);
    }

    /**
     * SameDiff constructor with cache_position for in-place KV write mode.
     * When cachePosition is non-null, the op writes current K/V at that position
     * in past_key/past_value (in-place) instead of concatenating. This fixes causal
     * mask alignment for padded KV buffers.
     *
     * @param cachePosition Optional cache position [1] INT64 scalar, or null for standard concat
     */
    public OnnxMultiHeadAttention(SameDiff sd, SDVariable query, SDVariable key, SDVariable value,
                                  SDVariable attnBias, SDVariable pastKey, SDVariable pastValue,
                                  SDVariable cachePosition,
                                  int numHeads, double scale, boolean useCausalMask, int numOutputs) {
        super(null, sd, buildInputs(sd, query, key, value, attnBias, pastKey, pastValue, cachePosition, null, null), false);
        this.numHeads = numHeads;
        this.scale = scale;
        this.useCausalMask = useCausalMask;
        Preconditions.checkArgument(numOutputs >= 1 && numOutputs <= 3,
                "numOutputs must be in [1, 3], got %s", numOutputs);
        this.numOutputs = numOutputs;
        addIArgument(numHeads);
        addIArgument(useCausalMask ? 1 : 0);
        addTArgument(scale);
    }

    /**
     * SameDiff constructor with in-place cache_position and optional fused cached RoPE tables (cos, sin).
     * When ropeCos and ropeSin are non-null, Q and K are rotated inside the attention op (in-register
     * on CUDA direct GQA decode, or via cached RoPE fallback otherwise).
     */
    public OnnxMultiHeadAttention(SameDiff sd, SDVariable query, SDVariable key, SDVariable value,
                                  SDVariable attnBias, SDVariable pastKey, SDVariable pastValue,
                                  SDVariable cachePosition, SDVariable ropeCos, SDVariable ropeSin,
                                  int numHeads, double scale, boolean useCausalMask, int ropeType, int numOutputs) {
        super(null, sd, buildInputs(sd, query, key, value, attnBias, pastKey, pastValue, cachePosition, ropeCos, ropeSin), false);
        this.numHeads = numHeads;
        this.scale = scale;
        this.useCausalMask = useCausalMask;
        this.ropeType = ropeType;
        Preconditions.checkArgument(numOutputs >= 1 && numOutputs <= 3,
                "numOutputs must be in [1, 3], got %s", numOutputs);
        this.numOutputs = numOutputs;
        addIArgument(numHeads);
        addIArgument(useCausalMask ? 1 : 0);
        if (ropeCos != null && ropeSin != null) {
            addIArgument(ropeType);
        }
        addTArgument(scale);
    }

    /**
     * INDArray constructor for ONNX MultiHeadAttention.
     */
    public OnnxMultiHeadAttention(INDArray query, INDArray key, INDArray value,
                                   INDArray attnBias, INDArray pastKey, INDArray pastValue,
                                   int numHeads, double scale, boolean useCausalMask) {
        this(query, key, value, attnBias, pastKey, pastValue, numHeads, scale, useCausalMask, 3);
    }

    /**
     * INDArray constructor with explicit output count.
     */
    public OnnxMultiHeadAttention(INDArray query, INDArray key, INDArray value,
                                  INDArray attnBias, INDArray pastKey, INDArray pastValue,
                                  int numHeads, double scale, boolean useCausalMask, int numOutputs) {
        super(buildInputs(query, key, value, attnBias, pastKey, pastValue), null);
        this.numHeads = numHeads;
        this.scale = scale;
        this.useCausalMask = useCausalMask;
        Preconditions.checkArgument(numOutputs >= 1 && numOutputs <= 3,
                "numOutputs must be in [1, 3], got %s", numOutputs);
        this.numOutputs = numOutputs;
        addIArgument(numHeads);
        addIArgument(useCausalMask ? 1 : 0);
        addTArgument(scale);
    }

    /**
     * INDArray constructor with cachePosition (codegen-compatible, defaults numOutputs=3).
     */
    public OnnxMultiHeadAttention(INDArray query, INDArray key, INDArray value,
                                  INDArray attnBias, INDArray pastKey, INDArray pastValue,
                                  INDArray cachePosition,
                                  int numHeads, double scale, boolean useCausalMask) {
        this(query, key, value, attnBias, pastKey, pastValue, cachePosition, null, null,
                numHeads, scale, useCausalMask, 0, 3);
    }

    /**
     * INDArray constructor with cachePosition and optional fused cached RoPE tables (cos, sin).
     */
    public OnnxMultiHeadAttention(INDArray query, INDArray key, INDArray value,
                                  INDArray attnBias, INDArray pastKey, INDArray pastValue,
                                  INDArray cachePosition, INDArray ropeCos, INDArray ropeSin,
                                  int numHeads, double scale, boolean useCausalMask, int ropeType, int numOutputs) {
        super(buildInputs(query, key, value, attnBias, pastKey, pastValue, cachePosition, ropeCos, ropeSin), null);
        this.numHeads = numHeads;
        this.scale = scale;
        this.useCausalMask = useCausalMask;
        this.ropeType = ropeType;
        Preconditions.checkArgument(numOutputs >= 1 && numOutputs <= 3,
                "numOutputs must be in [1, 3], got %s", numOutputs);
        this.numOutputs = numOutputs;
        addIArgument(numHeads);
        addIArgument(useCausalMask ? 1 : 0);
        if (ropeCos != null && ropeSin != null) {
            addIArgument(ropeType);
        }
        addTArgument(scale);
    }

    private static SDVariable[] buildInputs(SameDiff sd, SDVariable query, SDVariable key, SDVariable value,
                                            SDVariable attnBias, SDVariable pastKey, SDVariable pastValue,
                                            SDVariable cachePosition) {
        return buildInputs(sd, query, key, value, attnBias, pastKey, pastValue, cachePosition, null, null);
    }

    private static SDVariable[] buildInputs(SameDiff sd, SDVariable query, SDVariable key, SDVariable value,
                                            SDVariable attnBias, SDVariable pastKey, SDVariable pastValue,
                                            SDVariable cachePosition, SDVariable ropeCos, SDVariable ropeSin) {
        List<SDVariable> inputs = new ArrayList<>();
        inputs.add(query);
        inputs.add(key);
        inputs.add(value);
        inputs.add(attnBias != null ? attnBias : sd.constant(Nd4j.empty(query.dataType())));
        inputs.add(pastKey != null ? pastKey : sd.constant(Nd4j.empty(query.dataType())));
        inputs.add(pastValue != null ? pastValue : sd.constant(Nd4j.empty(query.dataType())));
        if (cachePosition != null) {
            inputs.add(cachePosition);
            if (ropeCos != null && ropeSin != null) {
                inputs.add(ropeCos);
                inputs.add(ropeSin);
            }
        } else if (ropeCos != null && ropeSin != null) {
            inputs.add(sd.constant(Nd4j.empty(DataType.INT64)));
            inputs.add(ropeCos);
            inputs.add(ropeSin);
        }
        return inputs.toArray(new SDVariable[0]);
    }

    private static INDArray[] buildInputs(INDArray query, INDArray key, INDArray value,
                                          INDArray attnBias, INDArray pastKey, INDArray pastValue) {
        return buildInputs(query, key, value, attnBias, pastKey, pastValue, null, null, null);
    }

    private static INDArray[] buildInputs(INDArray query, INDArray key, INDArray value,
                                          INDArray attnBias, INDArray pastKey, INDArray pastValue,
                                          INDArray cachePosition, INDArray ropeCos, INDArray ropeSin) {
        // Always build at least 6 inputs to maintain positional semantics for C++ op
        // Use scalar placeholder (not empty!) for missing optional inputs to avoid null buffer issues
        // Empty arrays (e.g. [1,3,0,64] for initial KV cache) are treated as absent — the C++ op
        // also converts empty inputs to nullptr, so this is consistent.
        INDArray placeholder = Nd4j.scalar(query.dataType(), 0.0f);

        List<INDArray> inputs = new ArrayList<>();
        inputs.add(query);
        inputs.add(key);
        inputs.add(value);
        inputs.add((attnBias != null && !attnBias.isEmpty()) ? attnBias : placeholder);
        inputs.add((pastKey != null && !pastKey.isEmpty()) ? pastKey : placeholder);
        inputs.add((pastValue != null && !pastValue.isEmpty()) ? pastValue : placeholder);
        if (cachePosition != null) {
            inputs.add(cachePosition);
            if (ropeCos != null && ropeSin != null) {
                inputs.add(ropeCos);
                inputs.add(ropeSin);
            }
        } else if (ropeCos != null && ropeSin != null) {
            inputs.add(Nd4j.empty(DataType.INT64));
            inputs.add(ropeCos);
            inputs.add(ropeSin);
        }
        return inputs.toArray(new INDArray[0]);
    }

    @Override
    public String opName() {
        return "onnx_multi_head_attention";
    }

    /**
     * In-place KV mode (cache_position input 6 wired): past_key/past_value (4/5) are written at
     * cache_position directly in their persistent buffers.
     */
    @Override
    public boolean writesInputInPlace(int index, int wiredInputs) {
        return wiredInputs >= 7 && (index == 4 || index == 5);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (iArguments.size() > 0) {
            this.numHeads = iArguments.get(0).intValue();
        }
        if (iArguments.size() > 1) {
            this.useCausalMask = iArguments.get(1).intValue() != 0;
        }
        if (iArguments.size() > 2) {
            this.ropeType = iArguments.get(2).intValue();
        }
        if (tArguments.size() > 0) {
            this.scale = tArguments.get(0);
        }
    }

    @Override
    public void setPropertiesForFunction(Map<String, Object> properties) {
        // The op descriptor maps numHeads, useCausalMask and scale onto the op arguments the native
        // op reads: INT_ARG(0), INT_ARG(1) and T_ARG(0). numOutputs is not an op argument.
        super.setPropertiesForFunction(properties);
        Object nOut = properties.get("numOutputs");
        if (nOut instanceof Number) {
            this.numOutputs = ((Number) nOut).intValue();
        }
        Object rt = properties.get("ropeType");
        if (rt instanceof Number) {
            this.ropeType = ((Number) rt).intValue();
        }
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        // Not derived from the op descriptor: numOutputs is not an op argument, and clones and SDZ
        // reloads need it to rebuild the same outputs.
        Map<String, Object> ret = new LinkedHashMap<>();
        ret.put("numHeads", numHeads);
        ret.put("useCausalMask", useCausalMask);
        ret.put("scale", scale);
        ret.put("numOutputs", numOutputs);
        if (ropeType != 0) {
            ret.put("ropeType", ropeType);
        }
        return ret;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && dataTypes.size() >= 3,
                "Expected at least 3 input datatypes, got %s", dataTypes);
        DataType qType = dataTypes.get(0);
        DataType kType = dataTypes.get(1);
        DataType vType = dataTypes.get(2);
        Preconditions.checkState(qType.isFPType(),
                "Query datatype must be floating point, got %s", qType);
        // The op's one compute and output dtype: the join (ADR-0166, DataType.resultType) of Q, K, V and
        // past_key/past_value (inputs 4/5), e.g. FusedRoPE promotes Q/K to FLOAT while V stays HALF. The
        // native op widens every operand to it and never narrows one to another's dtype
        // (onnx_multi_head_attention.cpp onnxMhaComputeType). An absent past is an empty or rank-0
        // placeholder built in the query's dtype (buildInputs), which leaves the join unchanged.
        DataType outputType = qType;
        if (kType.isFPType()) outputType = outputType.resultType(kType);
        if (vType.isFPType()) outputType = outputType.resultType(vType);
        for (int i = 4; i <= 5 && i < dataTypes.size(); i++) {
            if (dataTypes.get(i).isFPType()) outputType = outputType.resultType(dataTypes.get(i));
        }
        if (numOutputs == 1) {
            return Arrays.asList(outputType);
        } else if (numOutputs == 2) {
            return Arrays.asList(outputType, outputType);
        }
        return Arrays.asList(outputType, outputType, outputType);
    }

    @Override
    public List<DataBuffer> calculateOutputShape(OpContext oc) {
        // The native shape function declares all three outputs whatever numOutputs is.
        List<DataBuffer> shapes = super.calculateOutputShape(oc);
        if (shapes == null || shapes.size() <= numOutputs) {
            return shapes;
        }
        return new ArrayList<>(shapes.subList(0, numOutputs));
    }

    @Override
    public boolean initializeOutputs(OpContext ctx) {
        // The default allocates every shape the executioner returns, which would give an eager exec
        // all three outputs. The native op writes only the present outputs it is given.
        if (numOutputArguments() > 0 || isInplaceCall()) {
            return false;
        }
        List<DataBuffer> shapes = calculateOutputShape(ctx);
        Preconditions.checkState(shapes != null && !shapes.isEmpty(),
                "Op %s failed to calculate output shapes", opName());
        for (DataBuffer shape : shapes) {
            addOutputArgument(Nd4j.createFromDescriptor(shape));
        }
        return true;
    }

    @Override
    public int getNumOutputs() {
        return numOutputs;
    }

    /**
     * Enable or disable native built-in causal masking on this attention op (INT_ARG(1)).
     * Used by {@code GenerationPipeline} when a decoder's {@code causal_mask} placeholder is
     * consumed solely as {@code attnBias} by in-place KV {@code onnx_multi_head_attention} ops
     * so the op applies exact causal bounds via {@code cache_position + q} without materializing
     * a dense {@code [1, 1, seqQ, maxKvLen]} mask tensor.
     *
     * @param useCausalMask whether built-in causal masking should be active
     * @return this op
     */
    public OnnxMultiHeadAttention setUseCausalMask(boolean useCausalMask) {
        this.useCausalMask = useCausalMask;
        // I_ARG order: numHeads, useCausalMask, [ropeType]
        if (iArguments.size() > 1) {
            iArguments.set(1, useCausalMask ? 1L : 0L);
        } else {
            if (iArguments.isEmpty()) {
                iArguments.add((long) this.numHeads);
            }
            iArguments.add(useCausalMask ? 1L : 0L);
        }
        return this;
    }
}
