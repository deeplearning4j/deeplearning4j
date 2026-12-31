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

package org.nd4j.autodiff.samediff.lastkv;

import lombok.Getter;
import lombok.Setter;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Learnable (or fixed-ratio) sigmoid gate blending donor KV and local chunk KV:
 * {@code blended = alpha * donor + (1 - alpha) * own}.
 *
 * <p>Supports temperature annealing via {@link ProgressiveGateScheduler} and optional
 * independent key/value gates ({@code separateKv=true}).</p>
 */
public class ChunkBlendGate {

    private static final double MIN_TEMP = 1e-4;

    @Getter
    private final int numHeads;
    @Getter
    private final Double fixedRatio;
    @Getter
    private final boolean separateKv;
    @Getter
    @Setter
    private double temperature = 1.0;

    @Getter
    private final INDArray prevChunkAlpha;
    @Getter
    private final INDArray alphaKLogit;
    @Getter
    private final INDArray alphaVLogit;

    public ChunkBlendGate(int numHeads, double initLogit, Double fixedRatio, boolean separateKv) {
        Preconditions.checkArgument(numHeads >= 1, "numHeads must be >= 1, got %s", numHeads);
        this.numHeads = numHeads;
        this.fixedRatio = fixedRatio;
        this.separateKv = separateKv;

        long[] shape = new long[]{numHeads > 1 ? numHeads : 1};
        if (fixedRatio == null) {
            if (separateKv) {
                this.prevChunkAlpha = null;
                this.alphaKLogit = Nd4j.valueArrayOf(shape, initLogit, DataType.FLOAT);
                this.alphaVLogit = Nd4j.valueArrayOf(shape, initLogit, DataType.FLOAT);
            } else {
                this.prevChunkAlpha = Nd4j.valueArrayOf(shape, initLogit, DataType.FLOAT);
                this.alphaKLogit = null;
                this.alphaVLogit = null;
            }
        } else {
            Preconditions.checkArgument(fixedRatio > 0.0 && fixedRatio <= 1.0,
                    "fixedRatio must be in (0, 1], got %s", fixedRatio);
            this.prevChunkAlpha = null;
            this.alphaKLogit = null;
            this.alphaVLogit = null;
        }
    }

    public ChunkBlendGate(int numHeads) {
        this(numHeads, 0.0, null, false);
    }

    public List<String> registerVariables(SameDiff sd, String prefix) {
        Preconditions.checkNotNull(sd, "SameDiff must not be null");
        if (fixedRatio != null) {
            return Collections.emptyList();
        }
        String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
        List<String> names = new ArrayList<>();
        if (separateKv) {
            String kName = p + "alpha_k_logit";
            String vName = p + "alpha_v_logit";
            if (!sd.hasVariable(kName)) sd.var(kName, alphaKLogit);
            if (!sd.hasVariable(vName)) sd.var(vName, alphaVLogit);
            names.add(kName);
            names.add(vName);
        } else {
            String aName = p + "prev_chunk_alpha";
            if (!sd.hasVariable(aName)) sd.var(aName, prevChunkAlpha);
            names.add(aName);
        }
        return Collections.unmodifiableList(names);
    }

    /**
     * Eager {@code [alphaK, alphaV]} in {@code (0, 1]} weighting donor KV.
     */
    public INDArray[] getAlpha() {
        return getAlpha(null);
    }

    /**
     * Eager {@code [alphaK, alphaV]} with optional scalar override (e.g. from {@link ProgressiveGateScheduler}).
     */
    public INDArray[] getAlpha(Double overrideAlpha) {
        if (overrideAlpha != null) {
            INDArray ov = Nd4j.scalar(DataType.FLOAT, overrideAlpha);
            return new INDArray[]{ov, ov};
        }
        if (fixedRatio != null) {
            INDArray fx = Nd4j.scalar(DataType.FLOAT, fixedRatio);
            return new INDArray[]{fx, fx};
        }
        double temp = Math.max(temperature, MIN_TEMP);
        if (separateKv) {
            INDArray ak = Nd4j.nn().sigmoid(alphaKLogit.castTo(DataType.FLOAT).div(temp));
            INDArray av = Nd4j.nn().sigmoid(alphaVLogit.castTo(DataType.FLOAT).div(temp));
            return new INDArray[]{ak, av};
        }
        INDArray a = Nd4j.nn().sigmoid(prevChunkAlpha.castTo(DataType.FLOAT).div(temp));
        return new INDArray[]{a, a};
    }

    /**
     * Eager blend {@code alpha * donor + (1 - alpha) * own} broadcasting along {@code headDimAxis}.
     */
    public INDArray[] blend(
            INDArray kDonor, INDArray vDonor, INDArray kOwn, INDArray vOwn, int headDimAxis) {
        return blend(kDonor, vDonor, kOwn, vOwn, headDimAxis, null);
    }

    public INDArray[] blend(
            INDArray kDonor,
            INDArray vDonor,
            INDArray kOwn,
            INDArray vOwn,
            int headDimAxis,
            Double overrideAlpha) {
        INDArray[] alphas = getAlpha(overrideAlpha);
        INDArray ak = alphas[0];
        INDArray av = alphas[1];
        if (ak.length() > 1) {
            long[] viewShape = new long[kOwn.rank()];
            Arrays.fill(viewShape, 1L);
            viewShape[headDimAxis] = ak.length();
            ak = ak.reshape(viewShape);
            av = av.reshape(viewShape);
        }
        DataType kDt = kOwn.dataType();
        DataType vDt = vOwn.dataType();
        INDArray kBlend = kDonor.castTo(DataType.FLOAT).mul(ak)
                .add(kOwn.castTo(DataType.FLOAT).mul(ak.rsub(1.0)));
        INDArray vBlend = vDonor.castTo(DataType.FLOAT).mul(av)
                .add(vOwn.castTo(DataType.FLOAT).mul(av.rsub(1.0)));
        return new INDArray[]{
                kDt == DataType.FLOAT ? kBlend : kBlend.castTo(kDt),
                vDt == DataType.FLOAT ? vBlend : vBlend.castTo(vDt)
        };
    }

    /**
     * Differentiable SameDiff blend {@code alpha * donor + (1 - alpha) * own} along {@code headDimAxis}.
     */
    public SDVariable[] blend(
            SameDiff sd,
            String prefix,
            SDVariable kDonor,
            SDVariable vDonor,
            SDVariable kOwn,
            SDVariable vOwn,
            int rank,
            int headDimAxis,
            Double overrideAlpha) {
        SDVariable ak;
        SDVariable av;
        if (overrideAlpha != null) {
            ak = sd.constant(Nd4j.scalar(DataType.FLOAT, overrideAlpha));
            av = ak;
        } else if (fixedRatio != null) {
            ak = sd.constant(Nd4j.scalar(DataType.FLOAT, fixedRatio));
            av = ak;
        } else {
            registerVariables(sd, prefix);
            String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
            double temp = Math.max(temperature, MIN_TEMP);
            if (separateKv) {
                ak = sd.nn().sigmoid(sd.getVariable(p + "alpha_k_logit").castTo(DataType.FLOAT).div(temp));
                av = sd.nn().sigmoid(sd.getVariable(p + "alpha_v_logit").castTo(DataType.FLOAT).div(temp));
            } else {
                ak = sd.nn().sigmoid(sd.getVariable(p + "prev_chunk_alpha").castTo(DataType.FLOAT).div(temp));
                av = ak;
            }
            if (numHeads > 1) {
                long[] viewShape = new long[rank];
                Arrays.fill(viewShape, 1L);
                viewShape[headDimAxis] = numHeads;
                ak = ak.reshape(viewShape);
                av = av.reshape(viewShape);
            }
        }
        DataType kDt = kOwn.dataType();
        DataType vDt = vOwn.dataType();
        SDVariable one = sd.constant(Nd4j.scalar(DataType.FLOAT, 1.0f));
        SDVariable kBlend = kDonor.castTo(DataType.FLOAT).mul(ak)
                .add(kOwn.castTo(DataType.FLOAT).mul(one.sub(ak)));
        SDVariable vBlend = vDonor.castTo(DataType.FLOAT).mul(av)
                .add(vOwn.castTo(DataType.FLOAT).mul(one.sub(av)));
        return new SDVariable[]{
                kDt == DataType.FLOAT ? kBlend : kBlend.castTo(kDt),
                vDt == DataType.FLOAT ? vBlend : vBlend.castTo(vDt)
        };
    }

    public Map<String, INDArray> exportState(String prefix) {
        String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
        Map<String, INDArray> out = new LinkedHashMap<>();
        if (alphaKLogit != null) out.put(p + "alpha_k_logit", alphaKLogit.castTo(DataType.FLOAT).dup('c'));
        if (alphaVLogit != null) out.put(p + "alpha_v_logit", alphaVLogit.castTo(DataType.FLOAT).dup('c'));
        if (prevChunkAlpha != null) out.put(p + "prev_chunk_alpha", prevChunkAlpha.castTo(DataType.FLOAT).dup('c'));
        return out;
    }

    public void loadExportedState(Map<String, INDArray> state, String prefix) {
        Preconditions.checkNotNull(state, "state map must not be null");
        String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
        copyIfPresent(state, p + "alpha_k_logit", alphaKLogit);
        copyIfPresent(state, p + "alpha_v_logit", alphaVLogit);
        copyIfPresent(state, p + "prev_chunk_alpha", prevChunkAlpha);
    }

    private static void copyIfPresent(Map<String, INDArray> state, String key, INDArray target) {
        if (target == null) return;
        INDArray src = state.get(key);
        if (src != null) {
            target.assign(src.dataType() == target.dataType() ? src : src.castTo(target.dataType()));
            target.syncToDevice();
        }
    }
}
