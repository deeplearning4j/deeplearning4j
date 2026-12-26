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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

/**
 * Fused NemoChonk Gated Delta Product (GDP) pre-recurrence preparation op.
 *
 * <p>Slices causalConv1d output {@code [B, L, H*Dk + r*H*(Dk+Dv)]}, L2-normalizes Q and K,
 * computes {@code beta = sigmoid(betaLin)} and {@code g = clamp(softplus(alphaLin + dtBias) * ssmA, decayMin, 0)},
 * and expands to flattened Householder step layout {@code [B, L*r, H, ...]} (all FLOAT32) in one kernel.
 */
@NoArgsConstructor
public class GdpPrepareInputs extends DynamicCustomOp {

    public GdpPrepareInputs(SameDiff sameDiff, SDVariable convOut, SDVariable betaLin,
                            SDVariable alphaLin, SDVariable dtBias, SDVariable ssmA,
                            int h, int dk, int dv, int r, double l2Eps, double ssmDecayMin) {
        super(null, sameDiff, new SDVariable[]{convOut, betaLin, alphaLin, dtBias, ssmA}, false);
        addIArgument(h, dk, dv, r);
        addTArgument(l2Eps, ssmDecayMin);
    }

    public GdpPrepareInputs(INDArray convOut, INDArray betaLin, INDArray alphaLin,
                            INDArray dtBias, INDArray ssmA,
                            int h, int dk, int dv, int r, double l2Eps, double ssmDecayMin) {
        super(new INDArray[]{convOut, betaLin, alphaLin, dtBias, ssmA}, null);
        addIArgument(h, dk, dv, r);
        addTArgument(l2Eps, ssmDecayMin);
    }

    @Override
    public String opName() {
        return "gdp_prepare_inputs";
    }

    @Override
    public int getNumOutputs() {
        return 5;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Arrays.asList(DataType.FLOAT, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT);
    }
}
