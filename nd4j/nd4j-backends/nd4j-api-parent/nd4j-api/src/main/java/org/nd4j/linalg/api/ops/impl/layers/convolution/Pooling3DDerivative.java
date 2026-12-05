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

package org.nd4j.linalg.api.ops.impl.layers.convolution;

import lombok.Builder;
import lombok.NoArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling3DConfig;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;


/**
 * Pooling3DDerivative operation
 */
@Slf4j
@NoArgsConstructor
public class Pooling3DDerivative extends Pooling3D {

    @Builder(builderMethodName = "derivativeBuilder")
    public Pooling3DDerivative(SameDiff sameDiff, SDVariable[] inputs, INDArray[] inputArrays, INDArray[] outputs,
                               boolean inPlace, Pooling3DConfig pooling3DConfig, Pooling3DType type) {
        super(sameDiff, inputs, inputArrays, outputs, inPlace, pooling3DConfig, type);
    }


    @Override
    public String opName() {
        return getPoolingPrefix() + "pool3dnew_bp";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable u = f1.get(0);

        if (config.getType() == Pooling3DType.AVG) {
            // avgpool3dnew_bp never reads `input` (only gradO) - the same pure linear-scatter contract as
            // the 2D AVG case (convolutions_pooling2dBP.cpp poolingMode==1) - so its own adjoint is the
            // forward avgpool3dnew operator. (Pooling3DConfig has no divisor mode: addArgs() always writes
            // the native "exclude padding" flag, so there is only one AVG variant to match here.)
            SDVariable dGrad = new AvgPooling3D(sameDiff, u, config).outputVariable();
            return Arrays.asList(sameDiff.zerosLike(x), dGrad);
        }

        // MAX. (PNORM is unreachable: Pooling3D#getPoolingPrefix throws IllegalStateException for any type
        // other than MAX/AVG, so no valid graph can construct a PNORM Pooling3DDerivative in the first
        // place.) maxpool3dnew_bp recomputes the 3D-window argmax from `input`, the same discrete-selection
        // contract as the 2D MAX case, so dInput is zero a.e. dGrad reuses Pooling2DDerivative.maxModeDGrad
        // via max's separability across independent axis groups: max over a (kD,kH,kW) box equals
        // max_w(max_{d,h}(x)), so the true adjoint w.r.t. g (dGrad[od,oh,ow] = sum over the window of
        // indicator3D(d,h,w;od,oh,ow)*u[d,h,w]) factors as indicator3D = indicatorA(d,h;od,oh,w) *
        // indicatorB(w;od,oh,ow) - point (d,h,w) is the box's global argmax iff it is the (D,H)-argmax
        // within its own w-slice AND that slice's running max is the W-argmax. Summing the w-window first
        // (inner sum over indicatorB) gives exactly maxModeDGrad(y, u, wConfig)'s result shape; summing the
        // (D,H)-window afterwards (outer sum over indicatorA) is maxModeDGrad(x, ., dhConfig) applied to
        // that result - i.e. the chain rule through gradX_3d=DH_bp(x,W_bp(y,g)) differentiates the outer
        // DH_bp stage first, then the inner W_bp stage, each reusing the already-solved 2D MAX formula.
        SDVariable dGrad = maxMode3DDGrad(sameDiff, x, u, config);
        return Arrays.asList(sameDiff.zerosLike(x), dGrad);
    }

    private static SDVariable maxMode3DDGrad(SameDiff sameDiff, SDVariable x, SDVariable u, Pooling3DConfig config) {
        boolean ncdhw = config.isNCDHW();
        // x is the op's own forward data input - an ARRAY output of an earlier layer in a real
        // model - so every extent below is a graph value from sizeAt, not a static Java long;
        // reshape targets are built dynamically via stack() instead of literal dims.
        SDVariable bVar = sameDiff.sizeAt(x, 0);
        SDVariable cVar = ncdhw ? sameDiff.sizeAt(x, 1) : sameDiff.sizeAt(x, 4);
        SDVariable dVar = ncdhw ? sameDiff.sizeAt(x, 2) : sameDiff.sizeAt(x, 1);
        SDVariable hVar = ncdhw ? sameDiff.sizeAt(x, 3) : sameDiff.sizeAt(x, 2);
        SDVariable wVar = ncdhw ? sameDiff.sizeAt(x, 4) : sameDiff.sizeAt(x, 3);

        SDVariable xNcdhw = ncdhw ? x : sameDiff.permute(x, 0, 4, 1, 2, 3);
        SDVariable uNcdhw = ncdhw ? u : sameDiff.permute(u, 0, 4, 1, 2, 3);

        long kD = config.getKD(), kH = config.getKH(), kW = config.getKW();
        long sD = config.getSD(), sH = config.getSH(), sW = config.getSW();
        long pD = config.getPD(), pH = config.getPH(), pW = config.getPW();
        long dD = config.getDD(), dH = config.getDH(), dW = config.getDW();
        boolean sameMode = config.isSameMode();
        PaddingMode paddingMode = sameMode ? PaddingMode.SAME : PaddingMode.VALID;

        // Fold W into batch for the (D,H) stage; x and u both have input-shape [b,c,d,h,w] here, so they
        // reshape identically.
        SDVariable xForDH = sameDiff.permute(xNcdhw, 0, 4, 1, 2, 3).reshape(sameDiff.stack(0, bVar.mul(wVar), cVar, dVar, hVar));
        SDVariable uForDH = sameDiff.permute(uNcdhw, 0, 4, 1, 2, 3).reshape(sameDiff.stack(0, bVar.mul(wVar), cVar, dVar, hVar));
        Pooling2DConfig dhCfg = Pooling2DConfig.builder()
                .kH(kD).kW(kH).sH(sD).sW(sH).pH(pD).pW(pH).dH(dD).dW(dH)
                .paddingMode(paddingMode).isNHWC(false).type(Pooling2D.Pooling2DType.MAX).build();

        // Step 1 (outer stage first, by the chain rule): d(DH_bp(x,gradY))/d(gradY) applied to u.
        SDVariable dLdGradY2d = Pooling2DDerivative.maxModeDGrad(sameDiff, xForDH, uForDH, dhCfg); // [b*w,c,oD,oH]
        // oD/oH read off dLdGradY2d's own runtime shape (it is already [b*w,c,oD,oH]) instead of
        // recomputed via Convolution.outputSize, which needs a static Java long input.
        SDVariable oD = sameDiff.sizeAt(dLdGradY2d, 2);
        SDVariable oH = sameDiff.sizeAt(dLdGradY2d, 3);
        SDVariable dLdGradY = sameDiff.permute(dLdGradY2d.reshape(sameDiff.stack(0, bVar, wVar, cVar, oD, oH)), 0, 2, 3, 4, 1); // [b,c,oD,oH,w]

        // y = DH_pool(x) forward recompute, needed only to locate the W-stage's own argmax.
        SDVariable y2d = Pooling2D.sameDiffBuilder().sameDiff(sameDiff).inputs(new SDVariable[]{xForDH})
                .config(dhCfg).build().outputVariable(); // [b*w,c,oD,oH]
        SDVariable y = sameDiff.permute(y2d.reshape(sameDiff.stack(0, bVar, wVar, cVar, oD, oH)), 0, 2, 3, 4, 1); // [b,c,oD,oH,w]

        // Fold oD into batch for the W stage; y and dLdGradY both have input-shape [b,c,oD,oH,w] here.
        SDVariable yForW = sameDiff.permute(y, 0, 2, 1, 3, 4).reshape(sameDiff.stack(0, bVar.mul(oD), cVar, oH, wVar));
        SDVariable dLdGradYForW = sameDiff.permute(dLdGradY, 0, 2, 1, 3, 4).reshape(sameDiff.stack(0, bVar.mul(oD), cVar, oH, wVar));
        Pooling2DConfig wCfg = Pooling2DConfig.builder()
                .kH(1).kW(kW).sH(1).sW(sW).pH(0).pW(pW).dH(1).dW(dW)
                .paddingMode(paddingMode).isNHWC(false).type(Pooling2D.Pooling2DType.MAX).build();

        // Step 2 (inner stage second): d(W_bp(y,g))/dg applied to the step-1 result -> final dGrad.
        SDVariable dGrad2d = Pooling2DDerivative.maxModeDGrad(sameDiff, yForW, dLdGradYForW, wCfg); // [b*oD,c,oH,oW]

        // oW read off dGrad2d's own runtime shape (it is already [b*oD,c,oH,oW]), same reasoning as oD/oH.
        SDVariable oW = sameDiff.sizeAt(dGrad2d, 3);
        SDVariable dGradNcdhw = sameDiff.permute(dGrad2d.reshape(sameDiff.stack(0, bVar, oD, cVar, oH, oW)), 0, 2, 1, 3, 4); // [b,c,oD,oH,oW]

        return ncdhw ? dGradNcdhw : sameDiff.permute(dGradNcdhw, 0, 2, 3, 4, 1);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 2, "Expected 2 input data types for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
