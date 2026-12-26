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

import java.util.Collections;
import java.util.List;

/**
 * Fused NemoChonk GDP post-recurrence step-(r-1) extraction + norm_before_gate=false gated RMSNorm
 * + per-channel ssm_norm scale + output cast (with NVFP4 precomputedAmax fusion on CUDA).
 */
@NoArgsConstructor
public class GdpGatedRmsNorm extends DynamicCustomOp {

    private DataType outDtype;

    public GdpGatedRmsNorm(SameDiff sameDiff, SDVariable gdrOut, SDVariable gateLin, SDVariable ssmNormW,
                           int r, double eps, DataType outDtype) {
        super(null, sameDiff, new SDVariable[]{gdrOut, gateLin, ssmNormW}, false);
        this.outDtype = outDtype;
        addIArgument(r, dtypeCode(outDtype));
        addTArgument(eps);
    }

    public GdpGatedRmsNorm(INDArray gdrOut, INDArray gateLin, INDArray ssmNormW,
                           int r, double eps, DataType outDtype) {
        super(new INDArray[]{gdrOut, gateLin, ssmNormW}, null);
        this.outDtype = outDtype;
        addIArgument(r, dtypeCode(outDtype));
        addTArgument(eps);
    }

    private static int dtypeCode(DataType dt) {
        if (dt == null) return 0;
        if (dt == DataType.HALF) return 1;
        if (dt == DataType.BFLOAT16) return 2;
        if (dt == DataType.FLOAT) return 3;
        return 0;
    }

    private static DataType resolveOutDtype(DataType fallback, long code) {
        if (code == 1) return DataType.HALF;
        if (code == 2) return DataType.BFLOAT16;
        if (code == 3) return DataType.FLOAT;
        return fallback;
    }

    @Override
    public String opName() {
        return "gdp_gated_rms_norm";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        if (outDtype != null) {
            return Collections.singletonList(outDtype);
        }
        DataType fallback = (inputDataTypes != null && inputDataTypes.size() > 1)
                ? inputDataTypes.get(1) : DataType.FLOAT;
        long code = (iArguments != null && iArguments.size() > 1) ? iArguments.get(1) : 0;
        return Collections.singletonList(resolveOutDtype(fallback, code));
    }
}
