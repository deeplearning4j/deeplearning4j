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
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Gated Delta Rule recurrent state update.
 *
 * Implements the gated delta rule from arXiv:2412.06464 (ICLR 2025):
 *   S_t = exp(g_t) * S_{t-1} + beta_t * k_t (x) (v_t - exp(g_t) * S_{t-1}^T * k_t)
 *   output_t = S_t^T * q_t
 *
 * Inputs:
 *   0: Q      [B, L, H, D_k]
 *   1: K      [B, L, H, D_k]
 *   2: V      [B, L, H, D_v]
 *   3: beta   [B, L, H]
 *   4: gate      [B, L, H]
 *   5: stateIn   [B, H, D_k, D_v] (optional)
 *   6: actualLen scalar INT64, timesteps allowed to update state (optional)
 *
 * Outputs:
 *   0: output    [B, L, H, D_v]
 *   1: state_out [B, H, D_k, D_v]
 *
 * @author Eclipse Deeplearning4j Contributors
 */
@NoArgsConstructor
public class GatedDeltaRule extends DynamicCustomOp {

    public GatedDeltaRule(INDArray q, INDArray k, INDArray v, INDArray beta, INDArray gate) {
        this(q, k, v, beta, gate, null, null);
    }

    public GatedDeltaRule(INDArray q, INDArray k, INDArray v, INDArray beta, INDArray gate, INDArray stateIn) {
        this(q, k, v, beta, gate, stateIn, null);
    }

    public GatedDeltaRule(INDArray q, INDArray k, INDArray v, INDArray beta, INDArray gate,
                          INDArray stateIn, INDArray actualLen) {
        super(buildInputs(q, k, v, beta, gate, stateIn, actualLen), null);
    }

    /** Eager form of the in-place commit flag constructor (INT32 scalar, last input). */
    public GatedDeltaRule(INDArray q, INDArray k, INDArray v, INDArray beta, INDArray gate,
                          INDArray stateIn, INDArray actualLen, INDArray commitFlag) {
        super(withCommitFlag(buildInputs(q, k, v, beta, gate, stateIn, actualLen), stateIn, commitFlag), null);
        addIArgument(1);
    }

    static INDArray[] withCommitFlag(INDArray[] inputs, INDArray stateIn, INDArray commitFlag) {
        if (stateIn == null || commitFlag == null) {
            throw new IllegalArgumentException("gated_delta_rule: an in-place commit flag requires stateIn and a flag");
        }
        INDArray[] withFlag = Arrays.copyOf(inputs, inputs.length + 1);
        withFlag[inputs.length] = commitFlag;
        return withFlag;
    }

    public GatedDeltaRule(SameDiff sd, SDVariable q, SDVariable k, SDVariable v,
                          SDVariable beta, SDVariable gate) {
        this(sd, q, k, v, beta, gate, null, null);
    }

    public GatedDeltaRule(SameDiff sd, SDVariable q, SDVariable k, SDVariable v,
                          SDVariable beta, SDVariable gate, SDVariable stateIn) {
        this(sd, q, k, v, beta, gate, stateIn, null);
    }

    public GatedDeltaRule(SameDiff sd, SDVariable q, SDVariable k, SDVariable v,
                          SDVariable beta, SDVariable gate, SDVariable stateIn, SDVariable actualLen) {
        super(null, sd, buildSdInputs(q, k, v, beta, gate, stateIn, actualLen));
    }

    /**
     * With an in-place commit flag: an INT32 scalar input the op reads at run time (on the
     * device for CUDA). When it is nonzero the final state is written into {@code stateIn}
     * itself and the stateOut output is left unspecified; when zero the op behaves exactly
     * like the flagless form. Being data, one captured graph serves both modes, which lets
     * a decode loop commit recurrent state without copying it (the flag is set only around
     * executions that must commit). The flag is the last input and iArg 0 is 1.
     */
    public GatedDeltaRule(SameDiff sd, SDVariable q, SDVariable k, SDVariable v,
                          SDVariable beta, SDVariable gate, SDVariable stateIn, SDVariable actualLen,
                          SDVariable commitFlag) {
        super(null, sd, withCommitFlag(buildSdInputs(q, k, v, beta, gate, stateIn, actualLen),
                stateIn, commitFlag));
        addIArgument(1);
    }

    /** Appends the in-place commit flag as the last input (it requires a state input). */
    static SDVariable[] withCommitFlag(SDVariable[] inputs, SDVariable stateIn, SDVariable commitFlag) {
        if (stateIn == null || commitFlag == null) {
            throw new IllegalArgumentException("gated_delta_rule: an in-place commit flag requires stateIn and a flag");
        }
        SDVariable[] withFlag = Arrays.copyOf(inputs, inputs.length + 1);
        withFlag[inputs.length] = commitFlag;
        return withFlag;
    }

    private static INDArray[] buildInputs(INDArray q, INDArray k, INDArray v, INDArray beta, INDArray gate,
                                          INDArray stateIn, INDArray actualLen) {
        List<INDArray> inputs = new ArrayList<>();
        inputs.add(q);
        inputs.add(k);
        inputs.add(v);
        inputs.add(beta);
        inputs.add(gate);
        if (stateIn != null) inputs.add(stateIn);
        if (actualLen != null) inputs.add(actualLen);
        return inputs.toArray(new INDArray[0]);
    }

    private static SDVariable[] buildSdInputs(SDVariable q, SDVariable k, SDVariable v,
                                              SDVariable beta, SDVariable gate,
                                              SDVariable stateIn, SDVariable actualLen) {
        List<SDVariable> inputs = new ArrayList<>();
        inputs.add(q);
        inputs.add(k);
        inputs.add(v);
        inputs.add(beta);
        inputs.add(gate);
        if (stateIn != null) inputs.add(stateIn);
        if (actualLen != null) inputs.add(actualLen);
        return inputs.toArray(new SDVariable[0]);
    }

    @Override
    public String opName() {
        return "gated_delta_rule";
    }

    /**
     * With the in-place commit flag (iArg 0 is 1; the flag follows stateIn and an optional
     * actualLen) the recurrent state input (5) may be written in place.
     */
    @Override
    public boolean writesInputInPlace(int index, int wiredInputs) {
        return index == 5 && wiredInputs >= 7 && iArguments != null && !iArguments.isEmpty()
                && iArguments.get(0) == 1L;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        DataType dt = inputDataTypes.get(0);
        return Arrays.asList(dt, dt);
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }

    private static SDVariable castIfNeeded(SDVariable v, DataType target) {
        if (v == null || target == null || v.dataType() == target) {
            return v;
        }
        return v.castTo(target);
    }

    /**
     * Exact analytical backward pass for the gated delta rule using the WY / lower-triangular
     * solve representation (Yang et al., ICLR 2025, arXiv:2412.06464):
     * <pre>{@code
     *   G_t = sum_{j <= t} g_j
     *   D_{t,s} = 1_{t >= s} exp(G_t - G_s),  D_strict_{t,s} = 1_{t > s} exp(G_t - G_s)
     *   A = I + strictly_lower(beta_t * D_strict_{t,s} * (k_t^T k_s))
     *   B = beta_t * (v_t - exp(G_t) * S_0^T k_t)
     *   U = triangular_solve(A, B, lower=true, adjoint=false)
     *   O = exp(G) * (Q S_0) + (D_causal * (Q K^T)) U
     *   S_L = exp(G_{L-1}) * S_0 + K^T (exp(G_{L-1} - G) * U)
     * }</pre>
     * Differentiating through {@code A U = B} via {@code A^T dB = dU} (one adjoint
     * {@code triangular_solve}) yields exact gradients for Q, K, V, beta, gate, optional
     * {@code stateIn}, and optional fused raw-gate / QK-norm inputs across arbitrary dynamic
     * sequence lengths with no Python/Java loops and full CUDA graph / DSP replay support.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable[] inputs = args();
        Preconditions.checkState(inputs != null && inputs.length >= 5,
                "gated_delta_rule requires at least 5 inputs (Q, K, V, beta, gate)");
        List<SDVariable> ret = new ArrayList<>(inputs.length);
        for (int i = 0; i < inputs.length; i++) {
            ret.add(null);
        }

        SDVariable gradOut = (gradients != null && !gradients.isEmpty()) ? gradients.get(0) : null;
        SDVariable gradStateOut = (gradients != null && gradients.size() > 1) ? gradients.get(1) : null;
        if (gradOut == null && gradStateOut == null) {
            return ret;
        }

        int fuseRawGateMode = numIArguments() > 1 ? getIArgument(1).intValue() : 0;
        int gateParamCount = fuseRawGateMode == 1 ? 2 : (fuseRawGateMode == 2 ? 1 : 0);
        int baseWidth = inputs.length - gateParamCount;
        boolean hasCommitFlag = numIArguments() > 0 && getIArgument(0) == 1L;
        int stateInputsEnd = hasCommitFlag ? baseWidth - 1 : baseWidth;

        int stateInIdx = -1;
        int actualLenIdx = -1;
        for (int i = 5; i < stateInputsEnd; i++) {
            SDVariable opt = inputs[i];
            if (opt == null) {
                continue;
            }
            if (opt.dataType().isIntType()) {
                actualLenIdx = i;
            } else {
                stateInIdx = i;
            }
        }
        int dtBiasIdx = (fuseRawGateMode == 1) ? baseWidth : -1;
        int ssmAIdx = (fuseRawGateMode == 1) ? (baseWidth + 1) : (fuseRawGateMode == 2 ? baseWidth : -1);

        boolean fuseQkNorm = numIArguments() > 2 && getIArgument(2) == 1L;
        double qkNormEps = fuseQkNorm && numTArguments() >= 3 ? getTArgument(0) : -1.0;
        double qNormScale = fuseQkNorm && numTArguments() >= 3 ? getTArgument(1) : 1.0;
        double kNormScale = fuseQkNorm && numTArguments() >= 3 ? getTArgument(2) : 1.0;

        SDVariable qIn = inputs[0];
        SDVariable kIn = inputs[1];
        SDVariable vIn = inputs[2];
        SDVariable betaIn = inputs[3];
        SDVariable gateIn = inputs[4];
        SDVariable stateInVar = stateInIdx >= 0 ? inputs[stateInIdx] : null;
        SDVariable actualLenVar = actualLenIdx >= 0 ? inputs[actualLenIdx] : null;
        SDVariable dtBiasVar = dtBiasIdx >= 0 ? inputs[dtBiasIdx] : null;
        SDVariable ssmAVar = ssmAIdx >= 0 ? inputs[ssmAIdx] : null;

        // Accumulate in FLOAT for HALF/BFLOAT16 inputs (matching native AccT) and DOUBLE for DOUBLE.
        DataType computeType = qIn.dataType() == DataType.DOUBLE ? DataType.DOUBLE : DataType.FLOAT;

        SDVariable qRaw = castIfNeeded(qIn, computeType);       // [B, L, H_qk, D_k]
        SDVariable kRaw = castIfNeeded(kIn, computeType);       // [B, L, H_qk, D_k]
        SDVariable vBshd = castIfNeeded(vIn, computeType);      // [B, L, H_v, D_v]
        SDVariable betaRaw = castIfNeeded(betaIn, computeType); // [B, L, H_v]
        SDVariable gateRaw = castIfNeeded(gateIn, computeType); // [B, L, H_v]

        // Optional fused QK RMSNorm (matches normalizeQkTensorCpu_: scale / sqrt(mean(x^2) + eps))
        SDVariable qNormed = qRaw;
        SDVariable kNormed = kRaw;
        SDVariable qInvRms = null;
        SDVariable kInvRms = null;
        if (fuseQkNorm) {
            SDVariable epsScalar = sameDiff.constant(Nd4j.scalar(computeType, qkNormEps));
            qInvRms = sameDiff.math().rsqrt(qRaw.mul(qRaw).mean(true, -1).add(epsScalar));
            kInvRms = sameDiff.math().rsqrt(kRaw.mul(kRaw).mean(true, -1).add(epsScalar));
            qNormed = qRaw.mul(qInvRms).mul(qNormScale);
            kNormed = kRaw.mul(kInvRms).mul(kNormScale);
        }

        // Optional fused raw-gate activations: beta = sigmoid(rawBeta), gate = softplus(rawAlpha + dtBias) * ssmA
        SDVariable betaAct = betaRaw;
        SDVariable gateAct = gateRaw;
        SDVariable alphaPlusBias = null;
        SDVariable softplusAlpha = null;
        SDVariable ssmACast = null;
        if (fuseRawGateMode > 0) {
            betaAct = sameDiff.nn().sigmoid(betaRaw);
            alphaPlusBias = gateRaw;
            if (dtBiasVar != null) {
                alphaPlusBias = alphaPlusBias.add(castIfNeeded(dtBiasVar, computeType));
            }
            softplusAlpha = sameDiff.nn().softplus(alphaPlusBias);
            ssmACast = castIfNeeded(ssmAVar, computeType);
            gateAct = softplusAlpha.mul(ssmACast);
        }

        // Dynamic shapes
        SDVariable batch = sameDiff.sizeAt(qIn, 0);
        SDVariable seqLen = sameDiff.sizeAt(qIn, 1);
        SDVariable numQkHeads = sameDiff.sizeAt(qIn, 2);
        SDVariable headDimK = sameDiff.sizeAt(qIn, 3);
        SDVariable numVHeads = sameDiff.sizeAt(vIn, 2);
        SDVariable headsPerQkHead = numVHeads.div(numQkHeads);

        // Permute to head-major [B, H, L, D] and [B, H, L, 1]
        SDVariable qBhsd = AttentionBpSupport.bshdToBhsd(qNormed);  // [B, H_qk, L, D_k]
        SDVariable kBhsd = AttentionBpSupport.bshdToBhsd(kNormed);  // [B, H_qk, L, D_k]
        SDVariable v4 = AttentionBpSupport.bshdToBhsd(vBshd);       // [B, H_v, L, D_v]
        SDVariable q4 = AttentionBpSupport.gqaRepeat(
                sameDiff, qBhsd, batch, numQkHeads, headsPerQkHead, seqLen, headDimK);
        SDVariable k4 = AttentionBpSupport.gqaRepeat(
                sameDiff, kBhsd, batch, numQkHeads, headsPerQkHead, seqLen, headDimK);

        SDVariable betaCol = sameDiff.expandDims(betaAct.permute(0, 2, 1), -1); // [B, H_v, L, 1]
        SDVariable gCol = sameDiff.expandDims(gateAct.permute(0, 2, 1), -1);    // [B, H_v, L, 1]

        // Build dynamic [1, 1, L, L] causal, strict-lower, and identity masks
        SDVariable seqLenF = seqLen.castTo(computeType);
        SDVariable zero = sameDiff.constant(Nd4j.scalar(computeType, 0.0));
        SDVariable one = sameDiff.constant(Nd4j.scalar(computeType, 1.0));
        SDVariable idx = sameDiff.range(zero, seqLenF, one, computeType);           // [L]
        SDVariable rowIdx = sameDiff.expandDims(idx, 1);                             // [L, 1]
        SDVariable colIdx = sameDiff.expandDims(idx, 0);                             // [1, L]
        SDVariable lowerMask = rowIdx.gte(colIdx).castTo(computeType);               // [L, L]
        SDVariable strictLowerMask = rowIdx.gt(colIdx).castTo(computeType);          // [L, L]
        SDVariable eyeMask = lowerMask.sub(strictLowerMask);                         // [L, L]
        SDVariable lowerMask4 = sameDiff.expandDims(sameDiff.expandDims(lowerMask, 0), 0);
        SDVariable strictLowerMask4 = sameDiff.expandDims(sameDiff.expandDims(strictLowerMask, 0), 0);
        SDVariable eyeMask4 = sameDiff.expandDims(sameDiff.expandDims(eyeMask, 0), 0);

        SDVariable validCol = null;
        if (actualLenVar != null) {
            SDVariable valid1D = idx.lt(actualLenVar.castTo(computeType)).castTo(computeType); // [L]
            validCol = sameDiff.expandDims(sameDiff.expandDims(sameDiff.expandDims(valid1D, 0), 0), -1); // [1,1,L,1]
            betaCol = betaCol.mul(validCol);
            gCol = gCol.mul(validCol);
        }

        // Inclusive cumulative log-decay G_t = sum_{j <= t} g_j via lowerMask4 @ gCol
        SDVariable gCumCol = lowerMask4.mmul(gCol);                              // [B, H_v, L, 1]
        SDVariable gCumRow = gCumCol.permute(0, 1, 3, 2);                        // [B, H_v, 1, L]
        // Mask upper triangle BEFORE exp() so positive upper-triangle differences never overflow.
        SDVariable dCausal = sameDiff.math().exp(gCumCol.sub(gCumRow).mul(lowerMask4)).mul(lowerMask4);
        SDVariable dStrict = dCausal.mul(strictLowerMask4);

        // Gram matrix K @ K^T and unit lower-triangular system A = I + strictLower(beta * D_strict * (K K^T))
        SDVariable kGram = k4.mmul(null, k4, new MMulTranspose(false, true, false)); // [B, H_v, L, L]
        SDVariable betaDStrict = betaCol.mul(dStrict);                               // [B, H_v, L, L]
        SDVariable mMat = betaDStrict.mul(kGram);                                    // [B, H_v, L, L]
        SDVariable aMat = eyeMask4.add(mMat);                                        // [B, H_v, L, L]

        // Effective values V_eff = V - exp(G) * (K @ S_0)
        SDVariable s0 = stateInVar != null ? castIfNeeded(stateInVar, computeType) : null;
        SDVariable expG = null;
        SDVariable kS0 = null;
        SDVariable vEff = v4;
        if (s0 != null) {
            expG = sameDiff.math().exp(gCumCol);                                     // [B, H_v, L, 1]
            kS0 = k4.mmul(s0);                                                       // [B, H_v, L, D_v]
            vEff = v4.sub(expG.mul(kS0));
        }
        SDVariable bRhs = betaCol.mul(vEff);                                         // [B, H_v, L, D_v]
        SDVariable uMat = sameDiff.linalg().triangularSolve(aMat, bRhs, true, false); // [B, H_v, L, D_v]

        // Initialize gradient accumulators
        SDVariable dQ4 = null;
        SDVariable dK4 = null;
        SDVariable dU = null;
        SDVariable dS0 = null;
        SDVariable dGCumCol = null;
        SDVariable dGLast = null;
        SDVariable dDMat = null;

        // 1. Backprop from output O = C U + exp(G) * (Q @ S_0)
        if (gradOut != null) {
            SDVariable gOut4 = AttentionBpSupport.bshdToBhsd(castIfNeeded(gradOut, computeType));
            SDVariable qGram = q4.mmul(null, k4, new MMulTranspose(false, true, false)); // [B, H_v, L, L]
            SDVariable cMat = dCausal.mul(qGram);                                        // [B, H_v, L, L]

            SDVariable dC = gOut4.mmul(null, uMat, new MMulTranspose(false, true, false)); // [B, H_v, L, L]
            dU = cMat.mmul(null, gOut4, new MMulTranspose(true, false, false));            // [B, H_v, L, D_v]

            SDVariable dWC = dC.mul(dCausal);                                            // [B, H_v, L, L]
            dQ4 = dWC.mmul(k4);                                                          // [B, H_v, L, D_k]
            dK4 = dWC.mmul(null, q4, new MMulTranspose(true, false, false));             // [B, H_v, L, D_k]
            dDMat = dC.mul(cMat);                                                        // [B, H_v, L, L]

            if (s0 != null) {
                SDVariable expGOut = expG.mul(gOut4);                                    // [B, H_v, L, D_v]
                dQ4 = dQ4.add(expGOut.mmul(null, s0, new MMulTranspose(false, true, false)));
                dS0 = expG.mul(q4).mmul(null, gOut4, new MMulTranspose(true, false, false));
                SDVariable qS0 = q4.mmul(s0);
                dGCumCol = expGOut.mul(qS0).sum(true, -1);                               // [B, H_v, L, 1]
            }
        }

        // 2. Backprop from final recurrent state S_L = exp(G_{L-1}) * S_0 + K^T (exp(G_{L-1} - G) * U)
        if (gradStateOut != null) {
            SDVariable gState4 = castIfNeeded(gradStateOut, computeType);                // [B, H_v, D_k, D_v]
            SDVariable gLast = gCol.sum(true, -2);                                       // [B, H_v, 1, 1]
            SDVariable rDecay = sameDiff.math().exp(gLast.sub(gCumCol));                 // [B, H_v, L, 1]
            SDVariable kGradState = k4.mmul(gState4);                                    // [B, H_v, L, D_v]
            SDVariable dUState = rDecay.mul(kGradState);
            dU = (dU == null) ? dUState : dU.add(dUState);

            SDVariable rU = rDecay.mul(uMat);                                            // [B, H_v, L, D_v]
            SDVariable dKState = rU.mmul(null, gState4, new MMulTranspose(false, true, false));
            dK4 = (dK4 == null) ? dKState : dK4.add(dKState);

            SDVariable dR = rU.mul(kGradState).sum(true, -1);                            // [B, H_v, L, 1]
            dGCumCol = (dGCumCol == null) ? dR.neg() : dGCumCol.sub(dR);
            dGLast = dR.sum(true, -2);                                                   // [B, H_v, 1, 1]

            if (s0 != null) {
                SDVariable expGLast = sameDiff.math().exp(gLast);                        // [B, H_v, 1, 1]
                SDVariable dS0State = expGLast.mul(gState4);
                dS0 = (dS0 == null) ? dS0State : dS0.add(dS0State);
                SDVariable dGLastS0 = gState4.mul(expGLast.mul(s0)).sum(true, -2, -1);   // [B, H_v, 1, 1]
                dGLast = dGLast.add(dGLastS0);
            }
        }

        // 3. Backprop through A U = B_rhs via adjoint triangular solve A^T dB = dU
        SDVariable dBRhs = sameDiff.linalg().triangularSolve(aMat, dU, true, true);      // [B, H_v, L, D_v]
        SDVariable dM = dBRhs.mmul(null, uMat, new MMulTranspose(false, true, false))
                .neg().mul(strictLowerMask4);                                            // [B, H_v, L, L]

        // 4. Backprop through B_rhs = beta * (V - exp(G) * (K @ S_0))
        SDVariable dV4 = betaCol.mul(dBRhs);                                             // [B, H_v, L, D_v]
        SDVariable dBetaCol = dBRhs.mul(vEff).sum(true, -1);                             // [B, H_v, L, 1]
        if (s0 != null) {
            SDVariable dKS0Scaled = betaCol.mul(dBRhs).neg();                            // [B, H_v, L, D_v]
            SDVariable dKS0 = dKS0Scaled.mul(expG);                                      // [B, H_v, L, D_v]
            SDVariable dKInit = dKS0.mmul(null, s0, new MMulTranspose(false, true, false));
            dK4 = (dK4 == null) ? dKInit : dK4.add(dKInit);
            SDVariable dS0Rhs = k4.mmul(null, dKS0, new MMulTranspose(true, false, false));
            dS0 = (dS0 == null) ? dS0Rhs : dS0.add(dS0Rhs);
            SDVariable dGRhs = dKS0Scaled.mul(expG.mul(kS0)).sum(true, -1);              // [B, H_v, L, 1]
            dGCumCol = (dGCumCol == null) ? dGRhs : dGCumCol.add(dGRhs);
        }

        // 5. Backprop through M = (beta * D_strict) * (K K^T)
        dBetaCol = dBetaCol.add(dM.mul(dStrict.mul(kGram)).sum(true, -1));
        SDVariable dWM = dM.mul(betaDStrict);                                            // [B, H_v, L, L]
        SDVariable dKM = dWM.mmul(k4).add(dWM.mmul(null, k4, new MMulTranspose(true, false, false)));
        dK4 = (dK4 == null) ? dKM : dK4.add(dKM);
        SDVariable dDM = dM.mul(mMat);
        dDMat = (dDMat == null) ? dDM : dDMat.add(dDM);

        // 6. Backprop through D_{t,s} = exp(G_t - G_s) and G = lowerMask @ g
        SDVariable dGPair = dDMat.sum(true, -1).sub(dDMat.sum(true, -2).permute(0, 1, 3, 2)); // [B, H_v, L, 1]
        dGCumCol = (dGCumCol == null) ? dGPair : dGCumCol.add(dGPair);
        SDVariable dGCol = lowerMask4.mmul(null, dGCumCol, new MMulTranspose(true, false, false));
        if (dGLast != null) {
            dGCol = dGCol.add(dGLast);
        }
        if (validCol != null) {
            dBetaCol = dBetaCol.mul(validCol);
            dGCol = dGCol.mul(validCol);
        }

        // 7. Un-repeat Q/K heads (H_v -> H_qk) and restore BSHD / [B, L, H_v] layouts
        SDVariable dQNormed;
        if (dQ4 != null) {
            SDVariable dQBhsd = AttentionBpSupport.gqaUnRepeatSum(
                    sameDiff, dQ4, batch, numQkHeads, headsPerQkHead, seqLen, headDimK);
            dQNormed = AttentionBpSupport.bhsdToBshd(dQBhsd);
        } else {
            dQNormed = sameDiff.zerosLike(qRaw);
        }
        SDVariable dKBhsd = AttentionBpSupport.gqaUnRepeatSum(
                sameDiff, dK4, batch, numQkHeads, headsPerQkHead, seqLen, headDimK);
        SDVariable dKNormed = AttentionBpSupport.bhsdToBshd(dKBhsd);
        SDVariable dVBshd = AttentionBpSupport.bhsdToBshd(dV4);

        // Squeeze trailing 1 from [B, H_v, L, 1] -> [B, H_v, L] -> [B, L, H_v]
        SDVariable dBetaAct = sameDiff.squeeze(dBetaCol, -1).permute(0, 2, 1);
        SDVariable dGateAct = sameDiff.squeeze(dGCol, -1).permute(0, 2, 1);

        // 8. Chain rule through optional fused QK RMSNorm
        SDVariable dQFinal = dQNormed;
        SDVariable dKFinal = dKNormed;
        if (fuseQkNorm) {
            SDVariable qUnit = qRaw.mul(qInvRms);
            SDVariable kUnit = kRaw.mul(kInvRms);
            dQFinal = dQNormed.mul(qNormScale).sub(qUnit.mul(dQNormed.mul(qNormScale).mul(qUnit).mean(true, -1)))
                    .mul(qInvRms);
            dKFinal = dKNormed.mul(kNormScale).sub(kUnit.mul(dKNormed.mul(kNormScale).mul(kUnit).mean(true, -1)))
                    .mul(kInvRms);
        }

        // 9. Chain rule through optional fused raw-gate activations
        SDVariable dBetaFinal = dBetaAct;
        SDVariable dGateFinal = dGateAct;
        if (fuseRawGateMode > 0) {
            dBetaFinal = dBetaAct.mul(betaAct).mul(betaAct.rsub(1.0));
            SDVariable dSsmA = dGateAct.mul(softplusAlpha).sum(false, 0, 1);
            SDVariable dAlpha = dGateAct.mul(ssmACast).mul(sameDiff.nn().sigmoid(alphaPlusBias));
            dGateFinal = dAlpha;
            if (ssmAIdx >= 0) {
                ret.set(ssmAIdx, castIfNeeded(dSsmA, ssmAVar.dataType()));
            }
            if (dtBiasIdx >= 0) {
                ret.set(dtBiasIdx, castIfNeeded(dAlpha.sum(false, 0, 1), dtBiasVar.dataType()));
            }
        }

        ret.set(0, castIfNeeded(dQFinal, qIn.dataType()));
        ret.set(1, castIfNeeded(dKFinal, kIn.dataType()));
        ret.set(2, castIfNeeded(dVBshd, vIn.dataType()));
        ret.set(3, castIfNeeded(dBetaFinal, betaIn.dataType()));
        ret.set(4, castIfNeeded(dGateFinal, gateIn.dataType()));
        if (stateInIdx >= 0 && dS0 != null) {
            ret.set(stateInIdx, castIfNeeded(dS0, stateInVar.dataType()));
        }
        return ret;
    }
}
