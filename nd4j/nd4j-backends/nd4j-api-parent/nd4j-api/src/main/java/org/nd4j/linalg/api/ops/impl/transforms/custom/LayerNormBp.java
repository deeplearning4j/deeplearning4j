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
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;


@NoArgsConstructor
public class LayerNormBp extends DynamicCustomOp {

    private boolean noBias = false;
    private boolean channelsFirst;


    public LayerNormBp(@NonNull SameDiff sameDiff, @NonNull SDVariable input, @NonNull SDVariable gain, SDVariable bias, @NonNull SDVariable gradient, boolean channelsFirst, long... dimensions) {
        super(null, sameDiff, wrapFilterNull(input, gain, bias, gradient), false);
        this.noBias = bias == null;
        this.channelsFirst = channelsFirst;
        setDimensions(dimensions);
    }

    public LayerNormBp(@NonNull INDArray input, @NonNull INDArray gain, INDArray bias, @NonNull INDArray grad, @NonNull INDArray dLdx, @NonNull INDArray dLdg, INDArray dLdb, boolean channelsFirst, long... dimensions) {
        super("layer_norm_bp", wrapFilterNull(input, gain, bias, grad), wrapFilterNull(dLdx, dLdg, dLdb));
        this.noBias = bias == null;
        this.channelsFirst = channelsFirst;
        setDimensions(dimensions);
    }


    public LayerNormBp(SameDiff sameDiff, SDVariable input, SDVariable gain, SDVariable gradient, boolean channelsFirst, long... dimensions) {
        this(sameDiff, input, gain, null, gradient, channelsFirst, dimensions);
    }

    public LayerNormBp(INDArray input, INDArray gain, INDArray grad, INDArray dLdx, INDArray dLdg, boolean channelsFirst, long... dimensions) {
        this(input, gain, null, grad, dLdx, dLdg, null, channelsFirst, dimensions);
    }

    @Override
    public void setDimensions(long[] dimensions) {
        Preconditions.checkArgument(dimensions != null, "LayerNormBp: You have to provide dimensions");
        Preconditions.checkArgument(dimensions.length > 0, "LayerNormBp: You have to provide dimensions");

        this.dimensions = dimensions;
        this.iArguments.clear();
        addIArgument(dimensions);
        this.bArguments.clear();
        addBArgument(channelsFirst);
    }

    @Override
    public void configureFromArguments() {
        dimensions = iArgs();
        channelsFirst = !bArguments.isEmpty() && bArguments.get(0);
    }

    @Override
    public String opName() {
        return "layer_norm_bp";
    }


    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow name found for shape " + opName());
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx name found for shape " + opName());
    }

    /**
     * layer_norm_bp(x,gain,[bias],g) computes sigma=sqrt(var+1e-5) over {@code dimensions},
     * xhat=(x-mean)/sigma, dLdxHat=g*gain (gain broadcast along dimC), dLdx=coreBp(xhat,sigma,
     * dLdxHat), dLdgain=batchsum(g*xhat over all dims except dimC), dLdbias=batchsum(g). None
     * of dLdx/dLdgain/dLdbias depend on bias, so dL/dbias is always 0. coreBp(h) =
     * (1/sigma)*(h-mean(h)-xhat*mean(xhat*h)) is the adjoint of the standardize nonlinearity
     * (same shape as {@link StandardizeBp}'s core, with sigma including the layer-norm
     * epsilon); shared via {@link NormSecondOrder#coreBp} and
     * {@link NormSecondOrder#directSecondOrder}, which also recompute this op's own dLdx
     * output. The gain/bias channel-axis broadcast and the all-dims-except-dimC batchsum are
     * {@link NormSecondOrder#multiplyAlongChannel} / {@link NormSecondOrder#sumAllButChannel},
     * dimC-agnostic of rank. With dZ1/dZ2/dZ3 the upstream grads for (dLdx,dLdgain,
     * dLdbias):
     * - from dZ1: dL/d(dLdxHat) = coreBp(dZ1) (self-adjoint reapplication); this drives
     *   dL/dgain += batchsum(coreBp(dZ1)*g) and dL/dg += coreBp(dZ1)*gain, plus the
     *   StandardizeBp-shaped direct second-order term into dL/dx.
     * - from dZ2 (broadcast to Dgain along dimC): dL/dg += Dgain*xhat, dL/dx +=
     *   coreBp(Dgain*g) (first-order adjoint through xhat, weighted by Dgain*g).
     * - from dZ3 (broadcast to Dbias along dimC, bias case only): dL/dg += Dbias.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        noBias = args().length == 3;
        SDVariable x = arg(0);
        SDVariable gain = arg(1);
        SDVariable bias = noBias ? null : arg(2);
        SDVariable g = noBias ? arg(2) : arg(3);

        SDVariable dZ1 = f1.get(0);
        SDVariable dZ2 = f1.get(1);
        SDVariable dZ3 = noBias ? null : f1.get(2);

        SDVariable meanX = x.mean(true, dimensions);
        SDVariable xc = x.sub(meanX);
        SDVariable variance = xc.mul(xc).mean(true, dimensions);
        SDVariable sigma = sameDiff.math.sqrt(variance.add(1e-5));
        SDVariable xhat = xc.div(sigma);

        SDVariable onesX = sameDiff.onesLike(x);
        SDVariable gainReshaped = NormSecondOrder.multiplyAlongChannel(sameDiff, onesX, gain, channelsFirst);
        SDVariable dLdxHat = g.mul(gainReshaped);

        SDVariable coreDZ1 = NormSecondOrder.coreBp(xhat, sigma, dZ1, dimensions);
        SDVariable dLdx_viaDirect = NormSecondOrder.directSecondOrder(xhat, sigma, dLdxHat, dZ1, dimensions);

        SDVariable Dgain = NormSecondOrder.multiplyAlongChannel(sameDiff, onesX, dZ2, channelsFirst);
        SDVariable dLdx_viaGain = NormSecondOrder.coreBp(xhat, sigma, Dgain.mul(g), dimensions);

        SDVariable dLdx = dLdx_viaDirect.add(dLdx_viaGain);
        SDVariable dLdgain = NormSecondOrder.sumAllButChannel(sameDiff, x, gain, coreDZ1.mul(g), channelsFirst);

        SDVariable dLdg = coreDZ1.mul(gainReshaped).add(Dgain.mul(xhat));
        if (!noBias) {
            SDVariable Dbias = NormSecondOrder.multiplyAlongChannel(sameDiff, onesX, dZ3, channelsFirst);
            dLdg = dLdg.add(Dbias);
        }

        if (noBias) {
            return Arrays.asList(dLdx, dLdgain, dLdg);
        }
        SDVariable dLdbias = sameDiff.zerosLike(bias);
        return Arrays.asList(dLdx, dLdgain, dLdbias, dLdg);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        Preconditions.checkState(dataTypes != null && dataTypes.size() >= 3 && dataTypes.size() <= 4, "Expected exactly 3 or 4 input datatypes, got %s", dataTypes);
        DataType first = dataTypes.get(0);
        for (DataType dataType : dataTypes) {
            Preconditions.checkState(dataType.isFPType(), "Input %s datatype must be a floating point type, got datypes %s", dataTypes);
            Preconditions.checkState(first == dataType, "All datatypes must be same type, got input datatypes %s", dataTypes);
        }
        return dataTypes.subList(0, dataTypes.size()-1);
    }

    @Override
    public int getNumOutputs(){
        return noBias ? 2 : 3;
    }

}
