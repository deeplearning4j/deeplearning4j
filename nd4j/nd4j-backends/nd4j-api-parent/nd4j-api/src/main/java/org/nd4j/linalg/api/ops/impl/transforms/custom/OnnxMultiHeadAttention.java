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
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.AddBpOp;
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

    private static boolean isPresentOptionalInput(SDVariable v) {
        if (v == null) {
            return false;
        }
        if (v.getVariableType() == VariableType.CONSTANT) {
            INDArray arr = v.getArr();
            if (arr == null || arr.isEmpty() || arr.rank() == 0) {
                return false;
            }
        }
        return true;
    }

    private static SDVariable castIfNeeded(SDVariable v, DataType target) {
        if (v == null || target == null || v.dataType() == target) {
            return v;
        }
        return v.castTo(target);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable[] inputs = args();
        Preconditions.checkState(inputs != null && inputs.length >= 3,
                "onnx_multi_head_attention requires at least 3 inputs (query, key, value)");
        List<SDVariable> ret = new ArrayList<>(inputs.length);
        for (int i = 0; i < inputs.length; i++) {
            ret.add(null);
        }

        SDVariable gradOut = (gradients != null && !gradients.isEmpty()) ? gradients.get(0) : null;
        SDVariable gradPresentKey = (gradients != null && gradients.size() > 1) ? gradients.get(1) : null;
        SDVariable gradPresentValue = (gradients != null && gradients.size() > 2) ? gradients.get(2) : null;
        if (gradOut == null && gradPresentKey == null && gradPresentValue == null) {
            return ret;
        }

        SDVariable query = inputs[0];
        SDVariable key = inputs[1];
        SDVariable value = inputs[2];
        SDVariable attnBias = inputs.length > 3 ? inputs[3] : null;
        SDVariable pastKey = inputs.length > 4 ? inputs[4] : null;
        SDVariable pastValue = inputs.length > 5 ? inputs[5] : null;

        boolean hasAttnBias = isPresentOptionalInput(attnBias);
        boolean hasPast = isPresentOptionalInput(pastKey) && isPresentOptionalInput(pastValue);

        // Compute dtype matches forward onnxMhaComputeType (join of Q, K, V, pastKey, pastValue).
        DataType computeType = query.dataType();
        if (key.dataType().isFPType()) {
            computeType = computeType.resultType(key.dataType());
        }
        if (value.dataType().isFPType()) {
            computeType = computeType.resultType(value.dataType());
        }
        if (hasPast) {
            if (pastKey.dataType().isFPType()) {
                computeType = computeType.resultType(pastKey.dataType());
            }
            if (pastValue.dataType().isFPType()) {
                computeType = computeType.resultType(pastValue.dataType());
            }
        }

        SDVariable q = castIfNeeded(query, computeType);
        SDVariable k = castIfNeeded(key, computeType);
        SDVariable v = castIfNeeded(value, computeType);

        // Derive all head/sequence extents dynamically so variable-shape training works cleanly.
        SDVariable batch = sameDiff.sizeAt(query, 0);
        SDVariable seqQ = sameDiff.sizeAt(query, 1);
        SDVariable qHidden = sameDiff.sizeAt(query, 2);
        SDVariable seqKV = sameDiff.sizeAt(key, 1);
        SDVariable kHidden = sameDiff.sizeAt(key, 2);
        SDVariable vHidden = sameDiff.sizeAt(value, 2);

        SDVariable numHeadsVar = sameDiff.constant(Nd4j.scalar(DataType.INT64, (long) numHeads));
        SDVariable headDim = qHidden.div(numHeadsVar);
        SDVariable numKvHeadsVar = kHidden.div(headDim);
        SDVariable valueDim = vHidden.div(numKvHeadsVar);
        SDVariable headsPerKvHead = numHeadsVar.div(numKvHeadsVar);

        SDVariable batchVec = sameDiff.reshape(batch, 1);
        SDVariable seqQVec = sameDiff.reshape(seqQ, 1);
        SDVariable seqKVVec = sameDiff.reshape(seqKV, 1);
        SDVariable numHeadsVec = sameDiff.reshape(numHeadsVar, 1);
        SDVariable numKvHeadsVec = sameDiff.reshape(numKvHeadsVar, 1);
        SDVariable headDimVec = sameDiff.reshape(headDim, 1);
        SDVariable valueDimVec = sameDiff.reshape(valueDim, 1);

        SDVariable shapeQ4Bshd = sameDiff.concat(0, batchVec, seqQVec, numHeadsVec, headDimVec);
        SDVariable shapeOut4Bshd = sameDiff.concat(0, batchVec, seqQVec, numHeadsVec, valueDimVec);
        SDVariable shapeK4Bshd = sameDiff.concat(0, batchVec, seqKVVec, numKvHeadsVec, headDimVec);
        SDVariable shapeV4Bshd = sameDiff.concat(0, batchVec, seqKVVec, numKvHeadsVec, valueDimVec);

        SDVariable qBhsd = AttentionBpSupport.bshdToBhsd(q.reshape(shapeQ4Bshd));
        SDVariable kCurBhsd = AttentionBpSupport.bshdToBhsd(k.reshape(shapeK4Bshd));
        SDVariable vCurBhsd = AttentionBpSupport.bshdToBhsd(v.reshape(shapeV4Bshd));

        SDVariable kFullBhsd;
        SDVariable vFullBhsd;
        SDVariable pastSeq = null;
        SDVariable totalSeqKV;
        if (hasPast) {
            SDVariable pastKC = castIfNeeded(pastKey, computeType);
            SDVariable pastVC = castIfNeeded(pastValue, computeType);
            kFullBhsd = sameDiff.concat(2, pastKC, kCurBhsd);
            vFullBhsd = sameDiff.concat(2, pastVC, vCurBhsd);
            pastSeq = sameDiff.sizeAt(pastKey, 2);
            totalSeqKV = pastSeq.add(seqKV);
        } else {
            kFullBhsd = kCurBhsd;
            vFullBhsd = vCurBhsd;
            totalSeqKV = seqKV;
        }

        SDVariable dQ = null;
        SDVariable dKFullBhsd = null;
        SDVariable dVFullBhsd = null;
        SDVariable dAttnBias = null;

        if (gradOut != null) {
            SDVariable kExp4 = AttentionBpSupport.gqaRepeat(
                    sameDiff, kFullBhsd, batch, numKvHeadsVar, headsPerKvHead, totalSeqKV, headDim);
            SDVariable vExp4 = AttentionBpSupport.gqaRepeat(
                    sameDiff, vFullBhsd, batch, numKvHeadsVar, headsPerKvHead, totalSeqKV, valueDim);

            SDVariable scaleVar = scale > 0.0
                    ? sameDiff.constant(Nd4j.scalar(computeType, scale))
                    : sameDiff.math().sqrt(headDim.castTo(computeType)).rdiv(1.0);

            SDVariable rawScores4 = qBhsd.mmul(null, kExp4, new MMulTranspose(false, true, false));
            SDVariable scoresPreBias = rawScores4.mul(scaleVar);
            SDVariable scores4 = scoresPreBias;
            SDVariable attnBiasCast = null;
            if (hasAttnBias) {
                attnBiasCast = castIfNeeded(attnBias, computeType);
                scores4 = scores4.add(attnBiasCast);
            }
            if (useCausalMask) {
                SDVariable cBias = AttentionBpSupport.causalBias(sameDiff, computeType, seqQ, totalSeqKV);
                scores4 = scores4.add(cBias);
            }

            SDVariable probs4 = sameDiff.nn().softmax(scores4, -1);
            SDVariable dOutBhsd = AttentionBpSupport.bshdToBhsd(
                    castIfNeeded(gradOut, computeType).reshape(shapeOut4Bshd));

            // Backward through O = probs @ V_exp
            SDVariable dProbs4 = dOutBhsd.mmul(null, vExp4, new MMulTranspose(false, true, false));
            SDVariable dVExp4 = probs4.mmul(null, dOutBhsd, new MMulTranspose(true, false, false));

            // Backward through probs = softmax(scores, axis=-1)
            SDVariable rowSum4 = probs4.mul(dProbs4).sum(true, -1);
            SDVariable dScores4 = probs4.mul(dProbs4.sub(rowSum4));

            if (hasAttnBias && attnBias.dataType().isFPType()
                    && attnBias.getVariableType() != VariableType.CONSTANT
                    && attnBias.getVariableType() != VariableType.PLACEHOLDER) {
                SDVariable biasGrad = new AddBpOp(sameDiff, scoresPreBias, attnBiasCast, dScores4).outputVariables()[1];
                dAttnBias = castIfNeeded(biasGrad, attnBias.dataType());
            }

            // Backward through scores = (Q @ K_exp^T) * scale
            SDVariable dScoresScaled4 = dScores4.mul(scaleVar);
            SDVariable dQBhsd = dScoresScaled4.mmul(null, kExp4, MMulTranspose.allFalse());
            SDVariable dKExp4 = dScoresScaled4.mmul(null, qBhsd, new MMulTranspose(true, false, false));

            dQ = castIfNeeded(
                    AttentionBpSupport.bhsdToBshd(dQBhsd).reshape(sameDiff.shape(query)),
                    query.dataType());
            dKFullBhsd = AttentionBpSupport.gqaUnRepeatSum(
                    sameDiff, dKExp4, batch, numKvHeadsVar, headsPerKvHead, totalSeqKV, headDim);
            dVFullBhsd = AttentionBpSupport.gqaUnRepeatSum(
                    sameDiff, dVExp4, batch, numKvHeadsVar, headsPerKvHead, totalSeqKV, valueDim);
        }

        if (gradPresentKey != null) {
            SDVariable gpk = castIfNeeded(gradPresentKey, computeType);
            dKFullBhsd = (dKFullBhsd == null) ? gpk : dKFullBhsd.add(gpk);
        }
        if (gradPresentValue != null) {
            SDVariable gpv = castIfNeeded(gradPresentValue, computeType);
            dVFullBhsd = (dVFullBhsd == null) ? gpv : dVFullBhsd.add(gpv);
        }

        SDVariable dK = null;
        SDVariable dV = null;
        SDVariable dPastKey = null;
        SDVariable dPastValue = null;

        if (hasPast) {
            SDVariable zeroVec = sameDiff.constant(Nd4j.createFromArray(new long[]{0L}));
            SDVariable curBegin = sameDiff.concat(0, zeroVec, zeroVec, sameDiff.reshape(pastSeq, 1), zeroVec);
            SDVariable pastBegin = sameDiff.concat(0, zeroVec, zeroVec, zeroVec, zeroVec);
            if (dKFullBhsd != null) {
                SDVariable shapeKCurBhsd = sameDiff.concat(0, batchVec, numKvHeadsVec, seqKVVec, headDimVec);
                SDVariable dKCurBhsd = sameDiff.slice(dKFullBhsd, curBegin, shapeKCurBhsd);
                dK = castIfNeeded(
                        AttentionBpSupport.bhsdToBshd(dKCurBhsd).reshape(sameDiff.shape(key)),
                        key.dataType());
                if (pastKey.getVariableType() != VariableType.CONSTANT
                        && pastKey.getVariableType() != VariableType.PLACEHOLDER) {
                    dPastKey = castIfNeeded(
                            sameDiff.slice(dKFullBhsd, pastBegin, sameDiff.shape(pastKey)),
                            pastKey.dataType());
                }
            }
            if (dVFullBhsd != null) {
                SDVariable shapeVCurBhsd = sameDiff.concat(0, batchVec, numKvHeadsVec, seqKVVec, valueDimVec);
                SDVariable dVCurBhsd = sameDiff.slice(dVFullBhsd, curBegin, shapeVCurBhsd);
                dV = castIfNeeded(
                        AttentionBpSupport.bhsdToBshd(dVCurBhsd).reshape(sameDiff.shape(value)),
                        value.dataType());
                if (pastValue.getVariableType() != VariableType.CONSTANT
                        && pastValue.getVariableType() != VariableType.PLACEHOLDER) {
                    dPastValue = castIfNeeded(
                            sameDiff.slice(dVFullBhsd, pastBegin, sameDiff.shape(pastValue)),
                            pastValue.dataType());
                }
            }
        } else {
            if (dKFullBhsd != null) {
                dK = castIfNeeded(
                        AttentionBpSupport.bhsdToBshd(dKFullBhsd).reshape(sameDiff.shape(key)),
                        key.dataType());
            }
            if (dVFullBhsd != null) {
                dV = castIfNeeded(
                        AttentionBpSupport.bhsdToBshd(dVFullBhsd).reshape(sameDiff.shape(value)),
                        value.dataType());
            }
        }

        ret.set(0, dQ);
        ret.set(1, dK);
        ret.set(2, dV);
        if (inputs.length > 3) {
            ret.set(3, dAttnBias);
        }
        if (inputs.length > 4) {
            ret.set(4, dPastKey);
        }
        if (inputs.length > 5) {
            ret.set(5, dPastValue);
        }
        return ret;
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
