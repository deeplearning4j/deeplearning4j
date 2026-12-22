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
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftmaxBp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;


@NoArgsConstructor
public class DotProductAttentionV2Bp extends DynamicCustomOp {

    /** Input 10 (the forward's additive bias) is present: the op then emits dL/dBias as output 3. */
    private boolean hasBias;

    /**
     * Create a backpropagation op for dot product attention.
     *
     * @param sameDiff The SameDiff instance
     * @param queries Query tensor [batch, Tq, dim]
     * @param values Value tensor [batch, Tv, dim]
     * @param keys Key tensor [batch, Tv, dim]
     * @param eps Gradient from upstream [batch, Tq, dim]
     * @param queryMask Query mask [batch, Tq] or null
     * @param valueMask Value mask [batch, Tv] or null
     * @param attentionScoresOut Forward pass attention output
     * @param attentionScoreWeights Forward pass attention weights (after softmax)
     * @param attentionScoresLogits Forward pass attention logits (before softmax)
     * @param dropoutMask Forward pass dropout mask or null
     * @param scaleFactor Scale factor for attention scores
     * @param dropout Dropout probability
     * @param useCausalMask Whether causal mask was applied
     * @param training Whether in training mode
     */
    public DotProductAttentionV2Bp(SameDiff sameDiff,
                                   SDVariable queries,
                                   SDVariable values,
                                   SDVariable keys,
                                   SDVariable eps,
                                   SDVariable queryMask,
                                   SDVariable valueMask,
                                   SDVariable attentionScoresOut,
                                   SDVariable attentionScoreWeights,
                                   SDVariable attentionScoresLogits,
                                   SDVariable dropoutMask,
                                   double scaleFactor,
                                   double dropout,
                                   boolean useCausalMask,
                                   boolean training) {
        this(sameDiff, queries, values, keys, eps, queryMask, valueMask, attentionScoresOut, attentionScoreWeights,
                attentionScoresLogits, dropoutMask, null, scaleFactor, dropout, useCausalMask, training);
    }

    /**
     * Backpropagation op that also differentiates the forward's additive attention bias.
     *
     * @param attentionBias the forward's additive bias (input 10), or null for no bias gradient. When present
     *                      the op emits dL/dBias as output 3, with the bias's own shape and the query dtype:
     *                      dL/dlogits = P * (dP - rowsum(dP * P)) summed over the bias's broadcast dimensions
     *                      (the same layout normalisation as the forward, including the ONNX
     *                      [..., seqKV, seqQ] flip)
     * @see #DotProductAttentionV2Bp(SameDiff, SDVariable, SDVariable, SDVariable, SDVariable, SDVariable,
     *      SDVariable, SDVariable, SDVariable, SDVariable, SDVariable, double, double, boolean, boolean)
     */
    public DotProductAttentionV2Bp(SameDiff sameDiff,
                                   SDVariable queries,
                                   SDVariable values,
                                   SDVariable keys,
                                   SDVariable eps,
                                   SDVariable queryMask,
                                   SDVariable valueMask,
                                   SDVariable attentionScoresOut,
                                   SDVariable attentionScoreWeights,
                                   SDVariable attentionScoresLogits,
                                   SDVariable dropoutMask,
                                   SDVariable attentionBias,
                                   double scaleFactor,
                                   double dropout,
                                   boolean useCausalMask,
                                   boolean training) {
        this(sameDiff, queries, values, keys, eps, queryMask, valueMask, attentionScoresOut, attentionScoreWeights,
                attentionScoresLogits, dropoutMask, attentionBias, scaleFactor, dropout, useCausalMask, training, 0);
    }

    public DotProductAttentionV2Bp(SameDiff sameDiff,
                                   SDVariable queries,
                                   SDVariable values,
                                   SDVariable keys,
                                   SDVariable eps,
                                   SDVariable queryMask,
                                   SDVariable valueMask,
                                   SDVariable attentionScoresOut,
                                   SDVariable attentionScoreWeights,
                                   SDVariable attentionScoresLogits,
                                   SDVariable dropoutMask,
                                   SDVariable attentionBias,
                                   double scaleFactor,
                                   double dropout,
                                   boolean useCausalMask,
                                   boolean training,
                                   int windowSize) {
        super(null, sameDiff, inputs(sameDiff, queries, values, keys, attentionScoresOut,
                attentionScoreWeights, attentionScoresLogits, eps, dropoutMask, queryMask, valueMask,
                attentionBias), false);
        if (windowSize < 0) {
            throw new IllegalArgumentException(
                    "dot_product_attention_v2_bp sliding window size must be >= 0, got " + windowSize);
        }
        this.hasBias = attentionBias != null;
        // T_ARG order: scale, dropout (same as forward pass)
        addTArgument(scaleFactor, dropout);
        // B_ARG order: useCausalMask, training (same as forward pass), then hasDropoutMask/
        // hasQueryMask - recorded here (a plain null-check on the named constructor parameter,
        // always resolvable even when the parameter itself, if non-null, is ARRAY-typed) because
        // doDiff() cannot otherwise tell "a real dropout/query mask was passed" apart from "this
        // input is the empty-tensor sentinel inputs() substitutes for a null mask" without reading
        // arg(7)/arg(8)'s shape, which is unconditionally null for an ARRAY-typed variable. The
        // native op already reads B_ARGs defensively (block.numB() > n), so appending more here is
        // safe for it.
        addBArgument(useCausalMask, training, dropoutMask != null, queryMask != null);
        if (windowSize > 0) {
            addIArgument(windowSize);
        }
    }

    private static SDVariable[] inputs(SameDiff sd,
                                       SDVariable queries,
                                       SDVariable values,
                                       SDVariable keys,
                                       SDVariable attentionScoresOut,
                                       SDVariable attentionScoreWeights,
                                       SDVariable attentionScoresLogits,
                                       SDVariable eps,
                                       SDVariable dropoutMask,
                                       SDVariable queryMask,
                                       SDVariable valueMask,
                                       SDVariable attentionBias) {
        // C++ expects inputs in this order:
        // 0: queries, 1: values, 2: keys
        // 3: attentionScoresOut, 4: attentionScoreWeights, 5: attentionScoreLogits
        // 6: eps
        // 7: dropoutMask (if exists, else empty)
        // 8: queryMask, 9: valueMask
        // 10: attentionBias (optional; only appended when present -> output 3 = dL/dBias)
        List<SDVariable> inputs = new ArrayList<>();
        inputs.add(queries);                                    // 0
        inputs.add(values);                                     // 1
        inputs.add(keys == null ? values : keys);               // 2
        inputs.add(attentionScoresOut);                         // 3
        inputs.add(attentionScoreWeights);                      // 4
        inputs.add(attentionScoresLogits);                      // 5
        inputs.add(eps);                                        // 6
        // Always add dropout mask at position 7 (empty if null) to keep mask positions consistent
        inputs.add(dropoutMask == null ? sd.constant(Nd4j.empty(queries.dataType())) : dropoutMask);  // 7
        inputs.add(queryMask == null ? sd.constant(Nd4j.empty(queries.dataType())) : queryMask);      // 8
        inputs.add(valueMask == null ? sd.constant(Nd4j.empty(queries.dataType())) : valueMask);      // 9
        if (attentionBias != null) {
            inputs.add(attentionBias);                                                                // 10
        }
        return inputs.toArray(new SDVariable[inputs.size()]);
    }

    @Override
    public void configureWithSameDiff(SameDiff sameDiff) {
        super.configureWithSameDiff(sameDiff);
        this.hasBias = args().length > 10;
    }


    @Override
    public String opName() {
        return "dot_product_attention_v2_bp";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad){
        SDVariable queries = arg(0);
        SDVariable values = arg(1);
        SDVariable keys = arg(2);
        SDVariable logits = arg(5);
        SDVariable epsVar = arg(6);
        boolean hasDropoutMask = numBArguments() > 2 && getBArgument(2);
        boolean hasQueryMask = numBArguments() > 3 && getBArgument(3);
        SDVariable dropoutKeepMask = hasDropoutMask ? arg(7) : null;
        SDVariable queryMask = hasQueryMask ? arg(8) : null;
        SDVariable bias = hasBias ? arg(10) : null;
        SDVariable uQ = grad.get(0);
        SDVariable uV = grad.get(1);
        SDVariable uK = grad.get(2);
        SDVariable uBias = hasBias ? grad.get(3) : null;

        double scaleArg = numTArguments() > 0 ? getTArgument(0) : 1.0;
        double dropout = numTArguments() > 1 ? getTArgument(1) : 0.0;
        boolean training = numBArguments() > 1 && getBArgument(1);
        boolean dropoutActive = training && dropout > 0.0 && dropoutKeepMask != null;
        double keepScale = 1.0 - dropout;
        // scale = 1/sqrt(dK): dK is queries' own last axis, read as a graph value via sizeAt
        // (negative-dim-normalized against the runtime rank) rather than a Java double computed
        // from a static shape read.
        SDVariable scale = scaleArg > 0.0
                ? sameDiff.constant(scaleArg)
                : sameDiff.constant(1.0).div(sameDiff.math().sqrt(sameDiff.sizeAt(queries, -1).castTo(DataType.DOUBLE)));
        int axis = -1; // softmax over Tv, dot_product_attention_v2's last axis regardless of rank

        // dot_product_attention_v2_bp's own gradient definition (comment above the native
        // CUSTOM_OP_IMPL(dot_product_attention_v2_bp, ...)) composes softmax/matmul/matmul_bp on
        // the cached logits exactly like DotProductAttentionBp; this reconstructs that chain as
        // real graph nodes (forward output/weights, arg(3)/arg(4), are never read by the native
        // helper - FlashAttentionHelper::backward is called with nullptr for both - so they only
        // need a zero gradient) and then differentiates it a second time.
        SDVariable p = sameDiff.nn().softmax(logits, axis);
        SDVariable epsEff = queryMask != null ? epsVar.mul(appendUnitDim(queryMask)) : epsVar;
        SDVariable pd = dropoutActive ? p.mul(dropoutKeepMask).div(keepScale) : p;

        MmulBp pdValuesBp = new MmulBp(sameDiff, pd, values, epsEff);
        SDVariable dPdFwd = pdValuesBp.outputVariables()[0];
        SDVariable dPFwd = dropoutActive ? dPdFwd.mul(dropoutKeepMask).div(keepScale) : dPdFwd;
        SDVariable rowSum = p.mul(dPFwd).sum(true, axis);
        SDVariable g = p.mul(dPFwd.sub(rowSum));
        SDVariable dS = g.mul(scale);

        // dQ=dS@K, dK=dS^T@Q is matmul_bp on logits_raw=matmul(queries,keys,transY=true); reuse
        // matmul_bp's own second-order formula (MmulBp.doDiff above) for its gradient.
        MmulBp qkBp = new MmulBp(sameDiff, queries, keys, dS, new MMulTranspose(false, true, false));
        List<SDVariable> qkGrads = qkBp.doDiff(Arrays.asList(uQ, uK));
        SDVariable gradQ = qkGrads.get(0);
        SDVariable gradK = qkGrads.get(1);
        SDVariable gradDSFromQK = qkGrads.get(2);

        SDVariable gradGFromDS = gradDSFromQK.mul(scale);
        SDVariable gradGFromBias = hasBias ? uBias.add(sameDiff.zerosLike(g)) : null;
        SDVariable gradG = gradGFromBias != null ? gradGFromDS.add(gradGFromBias) : gradGFromDS;

        // g=P*(dP-rowsum(P*dP)) is softmax_bp's own formula; its own gradient w.r.t. (P,dP) has
        // the same closed form used for DotProductAttentionBp's D=W*(dLdw-U) step above.
        SDVariable tAlongAxis = p.mul(gradG).sum(true, axis);
        SDVariable gradPFromG = gradG.mul(dPFwd.sub(rowSum)).sub(tAlongAxis.mul(dPFwd));
        SDVariable gradDPFromG = new SoftmaxBp(sameDiff, logits, gradG, p, axis).outputVariable();

        SDVariable gradDPdFromDP = dropoutActive ? gradDPFromG.mul(dropoutKeepMask).div(keepScale) : gradDPFromG;

        List<SDVariable> pdvGrads = pdValuesBp.doDiff(Arrays.asList(gradDPdFromDP, uV));
        SDVariable gradPdFromPdV = pdvGrads.get(0);
        SDVariable gradV = pdvGrads.get(1);
        SDVariable gradEpsEff = pdvGrads.get(2);

        SDVariable gradPFromPd = dropoutActive ? gradPdFromPdV.mul(dropoutKeepMask).div(keepScale) : gradPdFromPdV;
        SDVariable gradPTotal = gradPFromG.add(gradPFromPd);

        SDVariable gradLogits = new SoftmaxBp(sameDiff, logits, gradPTotal, p, axis).outputVariable();

        SDVariable gradEps = queryMask != null ? gradEpsEff.mul(appendUnitDim(queryMask)) : gradEpsEff;

        List<SDVariable> result = new ArrayList<>();
        result.add(gradQ);            // 0 queries
        result.add(gradV);            // 1 values
        result.add(gradK);            // 2 keys
        result.add(sameDiff.zerosLike(arg(3))); // 3 forward output: never read by the native helper
        result.add(sameDiff.zerosLike(arg(4))); // 4 forward weights: never read by the native helper
        result.add(gradLogits);       // 5 forward logits
        result.add(gradEps);          // 6 eps
        result.add(sameDiff.zerosLike(arg(7))); // 7 dropout keep mask: masks keep the native op's
        result.add(sameDiff.zerosLike(arg(8))); // 8 query mask: convention of never getting a gradient
        result.add(sameDiff.zerosLike(arg(9))); // 9 value mask
        if (hasBias) {
            // The bias's own value is never read (only its shape, to size dL/dBias), so it
            // carries no gradient either.
            result.add(sameDiff.zerosLike(bias));
        }
        return result;
    }

    private static SDVariable appendUnitDim(SDVariable v) {
        // expandDims' axis normalizes negative values against the actual runtime rank (axis=-1
        // appends after the last dim, confirmed against expand_dims.cpp), so this needs no
        // static shape read at all, unlike the literal-target-shape reshape it replaces.
        return v.getSameDiff().expandDims(v, -1);
    }

    @Override
    public int getNumOutputs() {
        // The C++ op emits dL/dBias (output 3) whenever input 10 exists.
        return hasBias || numInputArguments() > 10 ? 4 : 3;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        // Inputs 0-6 (queries, values, keys, forward output/weights/logits, eps) are floating point;
        // the gradients take the dtype of the input they differentiate. Inputs 7-9 (dropout keep
        // mask, query mask, value mask) may be BOOL/INT or empty placeholders, as the forward allows.
        Preconditions.checkState(dataTypes != null && dataTypes.size() >= 7,
                "Expected at least 7 input datatypes (queries, values, keys, output, weights, logits, eps), got %s", dataTypes);
        for (int i = 0; i < 7; i++) {
            Preconditions.checkState(dataTypes.get(i).isFPType(),
                    "Input %s datatype must be a floating point type, got datatypes %s", i, dataTypes);
        }
        // Output order: dL/dq, dL/dv, dL/dk, then dL/dBias (query dtype) when input 10 (bias) exists.
        if (dataTypes.size() > 10) {
            return Arrays.asList(dataTypes.get(0), dataTypes.get(1), dataTypes.get(2), dataTypes.get(0));
        }
        return Arrays.asList(dataTypes.get(0), dataTypes.get(1), dataTypes.get(2));
    }
}