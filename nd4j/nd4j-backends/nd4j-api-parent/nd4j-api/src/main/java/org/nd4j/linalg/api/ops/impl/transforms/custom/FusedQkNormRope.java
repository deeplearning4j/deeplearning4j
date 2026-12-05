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

import java.util.Arrays;
import java.util.List;

/**
 * Fused per-head RMSNorm + rotary position embedding of the queries and the keys
 * ({@code fused_qk_norm_rope}), as Qwen3 / Gemma-style QK-norm attention applies them.
 *
 * <p>Each output is {@code fused_rope(rms_norm(input, gamma, epsilon))}, bit-identical to
 * running {@link FusedRoPE} on the output of
 * {@code rms_norm} with the same rope type, position, frequency base/scale and rotated width,
 * without materializing the normalized tensor.</p>
 *
 * <p>Inputs: query [batch, seq, numQHeads, headDim], key [batch, seq, numKVHeads, headDim],
 * query gamma [headDim], key gamma [headDim], and an optional one-element start position
 * (any integer or floating type; a floating value truncates). Outputs: the normalized,
 * rotated queries and keys in their inputs' shapes and dtypes.</p>
 *
 * <p>iArgs: 0 ropeType ({@link FusedRoPE#ROPE_TYPE_STANDARD} split-half,
 * {@link FusedRoPE#ROPE_TYPE_NEOX} adjacent pairs), 1 positionOffset (used without the
 * position input), 2 rotaryDims (0 = headDim). tArgs: 0 epsilon, 1 freqBase, 2 freqScale.</p>
 */
@NoArgsConstructor
public class FusedQkNormRope extends DynamicCustomOp {

    @Getter private int ropeType = FusedRoPE.ROPE_TYPE_STANDARD;
    @Getter private long positionOffset = 0;
    @Getter private int rotaryDims = 0;
    @Getter private double epsilon = 1e-5;
    @Getter private double freqBase = 10000.0;
    @Getter private double freqScale = 1.0;

    /**
     * Canonical SameDiff constructor used by the generated API. A non-null position supplies
     * the start position; otherwise positionOffset is used.
     */
    public FusedQkNormRope(SameDiff sameDiff, SDVariable query, SDVariable key, SDVariable gammaQ,
                           SDVariable gammaK, SDVariable position, int ropeType, long positionOffset,
                           int rotaryDims, double epsilon, double freqBase, double freqScale) {
        super(null, sameDiff, position == null
                ? new SDVariable[]{query, key, gammaQ, gammaK}
                : new SDVariable[]{query, key, gammaQ, gammaK, position}, false);
        setArgs(ropeType, positionOffset, rotaryDims, epsilon, freqBase, freqScale);
    }

    /**
     * Canonical eager constructor used by the generated API. A non-null position supplies
     * the start position; otherwise positionOffset is used.
     */
    public FusedQkNormRope(INDArray query, INDArray key, INDArray gammaQ, INDArray gammaK, INDArray position,
                           int ropeType, long positionOffset, int rotaryDims, double epsilon, double freqBase,
                           double freqScale) {
        super(position == null
                ? new INDArray[]{query, key, gammaQ, gammaK}
                : new INDArray[]{query, key, gammaQ, gammaK, position}, null);
        setArgs(ropeType, positionOffset, rotaryDims, epsilon, freqBase, freqScale);
    }

    private void setArgs(int ropeType, long positionOffset, int rotaryDims, double epsilon, double freqBase,
                         double freqScale) {
        this.ropeType = ropeType;
        this.positionOffset = positionOffset;
        this.rotaryDims = rotaryDims;
        this.epsilon = epsilon;
        this.freqBase = freqBase;
        this.freqScale = freqScale;
        iArguments.clear();
        tArguments.clear();
        addIArgument(ropeType);
        addIArgument(positionOffset);
        addIArgument(rotaryDims);
        addTArgument(epsilon, freqBase, freqScale);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (iArguments.size() > 0) this.ropeType = iArguments.get(0).intValue();
        if (iArguments.size() > 1) this.positionOffset = iArguments.get(1).longValue();
        if (iArguments.size() > 2) this.rotaryDims = iArguments.get(2).intValue();
        if (tArguments.size() > 0) this.epsilon = tArguments.get(0);
        if (tArguments.size() > 1) this.freqBase = tArguments.get(1);
        if (tArguments.size() > 2) this.freqScale = tArguments.get(2);
    }

    @Override
    public String opName() {
        return "fused_qk_norm_rope";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(1));
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }
}
