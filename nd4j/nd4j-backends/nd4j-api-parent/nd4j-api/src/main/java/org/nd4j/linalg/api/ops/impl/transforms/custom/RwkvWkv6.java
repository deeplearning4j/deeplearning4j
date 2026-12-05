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
 * RWKV-6 WKV recurrence (RecurrentScanExpansion::RWKV_WKV6).
 *
 * Per time step t, per row r (state is [S, S], weighted outer-product update
 * with an additive bonus term folded into the output):
 *   state_t[r, c]  = td[r] * state_{t-1}[r, c] + k[r] * v[c]
 *   y_t[c]         = sum_r ( r_t[r] * state_t[r, c] + tf[r] * k[r] * v[c] )
 *
 * td (time-decay) is REQUIRED to be a per-row vector (RecurrentScanContract's
 * decayPerRow), unlike mamba2_ssm/gated_delta_rule's single shared scalar
 * decay. tf (time-first) is an additive output-only bonus
 * (RecurrentScanContract's hasOutputBonus) that is never applied to the
 * state update itself.
 *
 * Inputs:
 *   0: k     [B, T, H, S]
 *   1: v     [B, T, H, S]
 *   2: r     [B, T, H, S]
 *   3: tf    [H, S]          (time-first, additive output bonus)
 *   4: td    [B, T, H, S]    (time-decay, per-row)
 *   5: state [B, H, S, S]    (mandatory initial state)
 *
 * Outputs:
 *   0: y        [B, T, H, S]
 *   1: stateOut [B, H, S, S]
 *
 * @author Eclipse Deeplearning4j Contributors
 */
@NoArgsConstructor
public class RwkvWkv6 extends DynamicCustomOp {

    public RwkvWkv6(INDArray k, INDArray v, INDArray r, INDArray tf, INDArray td, INDArray state) {
        super(new INDArray[]{k, v, r, tf, td, state}, null);
    }

    public RwkvWkv6(SameDiff sd, SDVariable k, SDVariable v, SDVariable r, SDVariable tf, SDVariable td,
                     SDVariable state) {
        super(null, sd, new SDVariable[]{k, v, r, tf, td, state});
    }

    @Override
    public String opName() {
        return "rwkv_wkv6";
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
}
