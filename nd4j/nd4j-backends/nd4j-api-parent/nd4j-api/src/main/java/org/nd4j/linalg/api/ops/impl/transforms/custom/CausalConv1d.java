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
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Depthwise causal 1D convolution with state management.
 *
 * Used in Gated Delta Networks (GDN) and Mamba architectures.
 * Performs a causal (left-padded) depthwise 1D convolution.
 *
 * Inputs:
 *   0: x         [B, L, D]
 *   1: weight    [D, K] (wFormat=0) or [K, D] (wFormat=1)
 *   2: bias      [D] (optional)
 *   3: stateIn   [B, D, K-1] (optional)
 *   4: actualLen scalar INT64, real sequence length for stateOut (optional)
 *
 * Int args:
 *   0: activation (0=none, 1=SiLU/Swish)
 *   1: wFormat   (0=[D,K] PyTorch/ONNX default, 1=[K,D] TensorFlow)
 *
 * Outputs:
 *   0: output    [B, L, D]
 *   1: stateOut  [B, D, K-1]
 *
 * @author Eclipse Deeplearning4j Contributors
 */
@NoArgsConstructor
public class CausalConv1d extends DynamicCustomOp {

    public CausalConv1d(INDArray x, INDArray weight, INDArray bias, INDArray stateIn, int activation) {
        this(x, weight, bias, stateIn, null, activation, 0);
    }

    public CausalConv1d(INDArray x, INDArray weight, INDArray bias, INDArray stateIn, int activation, int wFormat) {
        this(x, weight, bias, stateIn, null, activation, wFormat);
    }

    public CausalConv1d(INDArray x, INDArray weight, INDArray bias, INDArray stateIn,
                        INDArray actualLen, int activation, int wFormat) {
        this(x, weight, bias, stateIn, actualLen, activation, wFormat, 1);
    }

    public CausalConv1d(INDArray x, INDArray weight, INDArray bias, INDArray stateIn,
                        INDArray actualLen, int activation, int wFormat, int dilation) {
        super(buildInputs(x, weight, bias, stateIn, actualLen), null);
        if (dilation == 1) {
            addIArgument(activation, wFormat);
        } else {
            addIArgument(activation, wFormat, dilation);
        }
    }

    public CausalConv1d(SameDiff sd, SDVariable x, SDVariable weight, SDVariable bias,
                        SDVariable stateIn, int activation) {
        this(sd, x, weight, bias, stateIn, null, activation, 0, 1);
    }

    public CausalConv1d(SameDiff sd, SDVariable x, SDVariable weight, SDVariable bias,
                        SDVariable stateIn, int activation, int wFormat) {
        this(sd, x, weight, bias, stateIn, null, activation, wFormat, 1);
    }

    public CausalConv1d(SameDiff sd, SDVariable x, SDVariable weight, SDVariable bias,
                        SDVariable stateIn, SDVariable actualLen, int activation, int wFormat) {
        this(sd, x, weight, bias, stateIn, actualLen, activation, wFormat, 1);
    }

    public CausalConv1d(SameDiff sd, SDVariable x, SDVariable weight, SDVariable bias,
                        SDVariable stateIn, SDVariable actualLen, int activation, int wFormat, int dilation) {
        super(null, sd, buildSdInputs(x, weight, bias, stateIn, actualLen));
        if (dilation == 1) {
            addIArgument(activation, wFormat);
        } else {
            addIArgument(activation, wFormat, dilation);
        }
    }

    private static INDArray[] buildInputs(INDArray x, INDArray weight, INDArray bias, INDArray stateIn,
                                          INDArray actualLen) {
        List<INDArray> inputs = new ArrayList<>();
        inputs.add(x);
        inputs.add(weight);
        if (bias != null) inputs.add(bias);
        if (stateIn != null) inputs.add(stateIn);
        if (actualLen != null) inputs.add(actualLen);
        return inputs.toArray(new INDArray[0]);
    }

    private static SDVariable[] buildSdInputs(SDVariable x, SDVariable weight, SDVariable bias, SDVariable stateIn,
                                              SDVariable actualLen) {
        List<SDVariable> inputs = new ArrayList<>();
        inputs.add(x);
        inputs.add(weight);
        if (bias != null) inputs.add(bias);
        if (stateIn != null) inputs.add(stateIn);
        if (actualLen != null) inputs.add(actualLen);
        return inputs.toArray(new SDVariable[0]);
    }

    @Override
    public String opName() {
        return "causal_conv1d";
    }

    /**
     * Mirrors the native shape function (generic/nn/causal_conv1d.cpp): the output and the state are
     * floating. A floating x keeps its type; an integer x is auto-cast by the op body to the default
     * floating type (DataTypeUtils::pickFloatingType), so declaring the raw integer type here would
     * disagree with the array the native op writes.
     */
    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        DataType x = inputDataTypes.get(0);
        DataType dt = x.isFPType() ? x : Nd4j.defaultFloatingPointType();
        DataType stateType = dt;
        int stateIdx = -1;
        if (sameDiff != null && args() != null) {
            SDVariable[] a = args();
            for (int i = 2; i < a.length && i < inputDataTypes.size(); i++) {
                long[] s = a[i] != null ? a[i].getShape() : null;
                if (s != null && s.length == 3) {
                    stateIdx = i;
                    break;
                }
            }
        } else if (inputArguments != null) {
            for (int i = 2; i < inputArguments.size() && i < inputDataTypes.size(); i++) {
                INDArray arr = inputArguments.get(i);
                if (arr != null && arr.rank() == 3) {
                    stateIdx = i;
                    break;
                }
            }
        }
        if (stateIdx < 0 && inputDataTypes.size() >= 3) {
            int end = inputDataTypes.size();
            if (inputDataTypes.get(end - 1) == DataType.INT64) {
                end--;
            }
            if (end >= 4) {
                stateIdx = 3;
            } else if (end == 3 && inputDataTypes.get(2).isFPType() && inputDataTypes.get(2) != x) {
                stateIdx = 2;
            }
        }
        if (stateIdx >= 0) {
            DataType st = inputDataTypes.get(stateIdx);
            stateType = st.isFPType() ? st : Nd4j.defaultFloatingPointType();
        }
        boolean emitFloat32 = numBArguments() > 0 && Boolean.TRUE.equals(getBArgument(0))
                && (dt == DataType.HALF || dt == DataType.BFLOAT16);
        DataType out0Dt = emitFloat32 ? DataType.FLOAT : dt;
        return Arrays.asList(out0Dt, stateType);
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable[] inputs = args();
        SDVariable x = inputs[0];
        SDVariable weight = inputs[1];
        SDVariable dOut = gradients.get(0);

        int activation = numIArguments() > 0 && getIArgument(0) == 1L ? 1 : 0;
        int wFormat = numIArguments() > 1 && getIArgument(1) != 0L ? 1 : 0;
        int dilation = numIArguments() > 2 ? getIArgument(2).intValue() : 1;

        // Identify optional bias / stateIn roles matching causal_conv1d.cpp
        int biasIdx = -1;
        int stateIdx = -1;
        for (int i = 2; i < inputs.length; i++) {
            SDVariable v = inputs[i];
            if (v == null || v.dataType() == DataType.INT64) {
                continue;
            }
            long[] s = v.getShape();
            if (s != null && s.length == 1 && biasIdx < 0) {
                biasIdx = i;
            } else if (s != null && s.length == 3 && stateIdx < 0) {
                stateIdx = i;
            }
        }
        SDVariable bias = biasIdx >= 0 ? inputs[biasIdx] : null;
        SDVariable stateIn = stateIdx >= 0 ? inputs[stateIdx] : null;

        // Chain rule through optional SiLU activation
        SDVariable dPre = dOut;
        if (activation == 1) {
            SDVariable pre = new CausalConv1d(sameDiff, x, weight, bias, stateIn, null, 0, wFormat, dilation)
                    .outputVariables()[0];
            if (pre.dataType() != dOut.dataType()) {
                pre = pre.castTo(dOut.dataType());
            }
            SDVariable sig = sameDiff.nn.sigmoid(pre);
            SDVariable siluGrad = sig.mul(pre.mul(sig.rsub(1.0)).add(1.0));
            dPre = dOut.mul(siluGrad);
        }

        // Exact anti-causal transpose conv for dX:
        // dX[b, s, d] = sum_{kk=0}^{K-1} dPre[b, s + kk*dilation, d] * w[d, K-1-kk]
        //             = reverse_t(causal_conv1d(reverse_t(dPre), w, activation=0))
        SDVariable dPreRev = new Reverse(sameDiff, dPre, 1L).outputVariable();
        SDVariable dXRev = new CausalConv1d(sameDiff, dPreRev, weight, null, null, null, 0, wFormat, dilation)
                .outputVariables()[0];
        SDVariable dX = new Reverse(sameDiff, dXRev, 1L).outputVariable();
        if (x.dataType() != null && x.dataType().isFPType() && dX.dataType() != x.dataType()) {
            dX = dX.castTo(x.dataType());
        }

        // dWeight (skip when weight is a frozen CONSTANT)
        SDVariable dW = null;
        if (weight.getVariableType() != VariableType.CONSTANT) {
            long[] wShape = weight.getShape();
            if (wShape != null && wShape.length == 2) {
                int kSize = (int) (wFormat == 0 ? wShape[1] : wShape[0]);
                SDVariable xF = x.dataType() == dPre.dataType() ? x : x.castTo(dPre.dataType());
                SDVariable bDim = sameDiff.sizeAt(xF, 0);
                SDVariable lDim = sameDiff.sizeAt(xF, 1);
                SDVariable dDim = sameDiff.sizeAt(xF, 2);
                SDVariable zero = sameDiff.constant(Nd4j.scalar(DataType.INT64, 0L));
                SDVariable[] tapGrads = new SDVariable[kSize];
                for (int k = 0; k < kSize; k++) {
                    long shift = (long) (kSize - 1 - k) * dilation;
                    if (shift == 0L) {
                        tapGrads[k] = dPre.mul(xF).sum(0, 1);
                    } else {
                        SDVariable shiftVar = sameDiff.constant(Nd4j.scalar(DataType.INT64, shift));
                        SDVariable len = lDim.sub(shiftVar);
                        SDVariable xSlice = sameDiff.slice(xF,
                                sameDiff.stack(0, zero, zero, zero),
                                sameDiff.stack(0, bDim, len, dDim));
                        SDVariable gSlice = sameDiff.slice(dPre,
                                sameDiff.stack(0, zero, shiftVar, zero),
                                sameDiff.stack(0, bDim, len, dDim));
                        tapGrads[k] = gSlice.mul(xSlice).sum(0, 1);
                    }
                }
                dW = sameDiff.stack(wFormat == 0 ? 1 : 0, tapGrads);
                if (weight.dataType() != null && weight.dataType().isFPType() && dW.dataType() != weight.dataType()) {
                    dW = dW.castTo(weight.dataType());
                }
            }
        }

        List<SDVariable> out = new ArrayList<>(inputs.length);
        out.add(dX);
        out.add(dW);
        for (int i = 2; i < inputs.length; i++) {
            if (i == biasIdx && bias.getVariableType() != VariableType.CONSTANT) {
                SDVariable dB = dPre.sum(0, 1);
                if (bias.dataType() != null && bias.dataType().isFPType() && dB.dataType() != bias.dataType()) {
                    dB = dB.castTo(bias.dataType());
                }
                out.add(dB);
            } else {
                out.add(null);
            }
        }
        return out;
    }
}
