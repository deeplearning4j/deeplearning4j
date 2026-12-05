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
 * RWKV-7 WKV recurrence, a generalized delta rule
 * (RecurrentScanExpansion::RWKV_WKV7).
 *
 * Per time step t, per row r: an independent state-feeding pre-reduction
 * folds the PRE-update state across rows (RecurrentScanContract's
 * hasStateFeedReduce), then the state update combines two outer-product
 * terms (RecurrentScanContract's hasSecondUpdateTerm):
 *   sa[c]          = sum_i ( a[i] * state_{t-1}[i, c] )
 *   state_t[r, c]  = w[r] * state_{t-1}[r, c] + k[r] * v[c] + b[r] * sa[c]
 *   y_t[c]         = sum_r ( r_t[r] * state_t[r, c] )
 *
 * Unlike RWKV6, the output reads state_post (no outputReadsPreUpdateState)
 * and there is no additive output bonus term.
 *
 * Inputs:
 *   0: r     [B, T, H, S]
 *   1: w     [B, T, H, S]    (per-row decay)
 *   2: k     [B, T, H, S]
 *   3: v     [B, T, H, S]
 *   4: a     [B, T, H, S]    (state-feeding pre-reduction weight)
 *   5: b     [B, T, H, S]    (second update-term row weight)
 *   6: state [B, H, S, S]    (mandatory initial state)
 *
 * Outputs:
 *   0: y        [B, T, H, S]
 *   1: stateOut [B, H, S, S]
 *
 * @author Eclipse Deeplearning4j Contributors
 */
@NoArgsConstructor
public class RwkvWkv7 extends DynamicCustomOp {

    public RwkvWkv7(INDArray r, INDArray w, INDArray k, INDArray v, INDArray a, INDArray b, INDArray state) {
        super(new INDArray[]{r, w, k, v, a, b, state}, null);
    }

    public RwkvWkv7(SameDiff sd, SDVariable r, SDVariable w, SDVariable k, SDVariable v, SDVariable a,
                     SDVariable b, SDVariable state) {
        super(null, sd, new SDVariable[]{r, w, k, v, a, b, state});
    }

    @Override
    public String opName() {
        return "rwkv_wkv7";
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
