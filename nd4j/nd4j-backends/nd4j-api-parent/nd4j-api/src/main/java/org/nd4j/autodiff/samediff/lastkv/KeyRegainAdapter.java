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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Lightweight per-layer key-norm gain + per-head V scale + local blend logit adapter.
 *
 * <p>Matches the parameter layout of LastKV AKV-Local consumer blocks
 * ({@code gain [D]}, {@code akv_v_log_scale [H]}, {@code akv_local_alpha_logit [H]}).</p>
 */
public class KeyRegainAdapter {

    @Getter
    private final int headDim;
    @Getter
    private final int numHeads;
    @Getter
    private final INDArray gain;
    @Getter
    private final INDArray akvVLogScale;
    @Getter
    private final INDArray akvLocalAlphaLogit;

    public KeyRegainAdapter(int headDim, int numHeads) {
        this(headDim, numHeads, -4.0);
    }

    public KeyRegainAdapter(int headDim, int numHeads, double initAlphaLogit) {
        Preconditions.checkArgument(headDim > 0 && numHeads > 0, "headDim and numHeads must be positive");
        this.headDim = headDim;
        this.numHeads = numHeads;
        this.gain = Nd4j.ones(DataType.FLOAT, headDim);
        this.akvVLogScale = Nd4j.zeros(DataType.FLOAT, numHeads);
        this.akvLocalAlphaLogit = Nd4j.valueArrayOf(new long[]{numHeads}, initAlphaLogit, DataType.FLOAT);
    }

    public List<String> registerVariables(SameDiff sd, String prefix) {
        Preconditions.checkNotNull(sd, "SameDiff must not be null");
        String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
        String gName = p + "gain";
        String vName = p + "akv_v_log_scale";
        String aName = p + "akv_local_alpha_logit";
        if (!sd.hasVariable(gName)) sd.var(gName, gain);
        if (!sd.hasVariable(vName)) sd.var(vName, akvVLogScale);
        if (!sd.hasVariable(aName)) sd.var(aName, akvLocalAlphaLogit);
        return Collections.unmodifiableList(Arrays.asList(gName, vName, aName));
    }

    /**
     * Eager per-head value scale {@code exp(akv_v_log_scale)}.
     */
    public INDArray vScale() {
        return Transforms.exp(akvVLogScale.castTo(DataType.FLOAT), true);
    }

    /**
     * Differentiable SameDiff per-head value scale {@code exp(akv_v_log_scale)}.
     */
    public SDVariable vScale(SameDiff sd, String prefix) {
        registerVariables(sd, prefix);
        String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
        return sd.math().exp(sd.getVariable(p + "akv_v_log_scale").castTo(DataType.FLOAT));
    }

    /**
     * Eager per-head local blend weight {@code sigmoid(akv_local_alpha_logit)}.
     */
    public INDArray alpha() {
        return Nd4j.nn().sigmoid(akvLocalAlphaLogit.castTo(DataType.FLOAT));
    }

    /**
     * Differentiable SameDiff per-head local blend weight {@code sigmoid(akv_local_alpha_logit)}.
     */
    public SDVariable alpha(SameDiff sd, String prefix) {
        registerVariables(sd, prefix);
        String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
        return sd.nn().sigmoid(sd.getVariable(p + "akv_local_alpha_logit").castTo(DataType.FLOAT));
    }

    /**
     * Apply per-dimension key gain {@code k * gain} eagerly.
     */
    public INDArray applyKeyGain(INDArray kBhsd) {
        DataType origDt = kBhsd.dataType();
        INDArray res = kBhsd.castTo(DataType.FLOAT).mul(gain.reshape(1, 1, 1, headDim));
        return origDt == DataType.FLOAT ? res : res.castTo(origDt);
    }

    /**
     * Apply per-dimension key gain {@code k * gain} in a SameDiff graph.
     */
    public SDVariable applyKeyGain(SameDiff sd, String prefix, SDVariable kBhsd) {
        registerVariables(sd, prefix);
        String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
        DataType origDt = kBhsd.dataType();
        SDVariable g = sd.getVariable(p + "gain").castTo(DataType.FLOAT).reshape(1, 1, 1, headDim);
        SDVariable res = kBhsd.castTo(DataType.FLOAT).mul(g);
        return origDt == DataType.FLOAT ? res : res.castTo(origDt);
    }

    public Map<String, INDArray> exportState(String prefix) {
        String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
        Map<String, INDArray> out = new LinkedHashMap<>();
        out.put(p + "gain", gain.castTo(DataType.FLOAT).dup('c'));
        out.put(p + "akv_v_log_scale", akvVLogScale.castTo(DataType.FLOAT).dup('c'));
        out.put(p + "akv_local_alpha_logit", akvLocalAlphaLogit.castTo(DataType.FLOAT).dup('c'));
        return out;
    }

    public void loadExportedState(Map<String, INDArray> state, String prefix) {
        Preconditions.checkNotNull(state, "state map must not be null");
        String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
        copyIfPresent(state, p + "gain", gain);
        copyIfPresent(state, p + "akv_v_log_scale", akvVLogScale);
        copyIfPresent(state, p + "akv_local_alpha_logit", akvLocalAlphaLogit);
    }

    private static void copyIfPresent(Map<String, INDArray> state, String key, INDArray target) {
        INDArray src = state.get(key);
        if (src != null) {
            target.assign(src.dataType() == target.dataType() ? src : src.castTo(target.dataType()));
            target.syncToDevice();
        }
    }
}
