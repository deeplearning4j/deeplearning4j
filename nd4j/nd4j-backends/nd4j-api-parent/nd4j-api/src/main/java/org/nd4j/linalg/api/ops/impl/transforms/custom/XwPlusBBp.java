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
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;


@NoArgsConstructor
public class XwPlusBBp extends DynamicCustomOp {


    private boolean aTranpose,bTranspose;


    public XwPlusBBp(SameDiff sameDiff, SDVariable input, SDVariable weights, SDVariable bias,SDVariable dldX, boolean transposeA, boolean transposeB) {
        super(null, sameDiff, new SDVariable[] {input, weights, bias,dldX}, false);
        addIArgument(transposeA ? 1 : 0, transposeB ? 1 : 0);
        this.aTranpose = transposeA;
        this.bTranspose = transposeB;
    }

    public XwPlusBBp(INDArray input, INDArray weights, INDArray bias) {
        super(new INDArray[] {input, weights, bias}, null);
    }

    public XwPlusBBp(INDArray[] inputs, INDArray output){
        super(inputs, wrapOrNull(output));
    }



    @Override
    public String opName() {
        return "xw_plus_b_bp";
    }


    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow name found for shape " + opName());
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx name found for shape " + opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradient) {
        SDVariable input = arg(0);
        SDVariable weights = arg(1);
        SDVariable bias = arg(2);
        SDVariable dLdz = arg(3);
        SDVariable uInput = gradient.get(0);
        SDVariable uWeights = gradient.get(1);
        SDVariable uBias = gradient.get(2);

        // xw_plus_b_bp's (dLdInput,dLdWeights) output is exactly matmul_bp(input, weights, dLdz)
        // under the op's own transpose convention (it applies matmul_bp to the already-transposed
        // views rather than transposing its inputs itself), so MmulBp.doDiff reused directly below
        // gives the full second-order gradient w.r.t. (input, weights, dLdz) in one call.
        MmulBp xwBp = new MmulBp(sameDiff, input, weights, dLdz, new MMulTranspose(aTranpose, bTranspose, false));
        List<SDVariable> xwGrads = xwBp.doDiff(Arrays.asList(uInput, uWeights));

        // dLdBias = sum(dLdz, axis=0) is linear in dLdz alone; its adjoint broadcasts uBias back
        // across the batch axis (numpy-broadcast add handles both a 1D and a [1,out] bias shape).
        SDVariable gDldz = xwGrads.get(2).add(uBias);

        return Arrays.asList(xwGrads.get(0), xwGrads.get(1), sameDiff.zerosLike(bias), gDldz);
    }


    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 4,
            "Expected 4 input data types (x, W, b, dL/dz), got %s", dataTypes);
        // dL/dx, dL/dW and dL/db are x's, W's and b's: each one's type when the floating-only outputs admit it,
        // otherwise the operands' joined floating type (xw_plus_b_bp's shape function, widened_gradient_operands.h).
        return JoinedFloatingOutputType.gradientsOf(dataTypes, 3);
    }

}
