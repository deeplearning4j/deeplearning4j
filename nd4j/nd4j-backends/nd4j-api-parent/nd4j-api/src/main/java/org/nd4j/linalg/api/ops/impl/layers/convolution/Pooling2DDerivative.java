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
import lombok.NonNull;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;


/**
 * Pooling2DDerivative operation
 */
@Slf4j
public class Pooling2DDerivative extends Pooling2D {
    @Builder(builderMethodName = "derivativeBuilder")
    public Pooling2DDerivative(SameDiff sameDiff, SDVariable[] inputs, Pooling2DConfig config) {
        super(sameDiff, inputs, config);
    }

    public Pooling2DDerivative(@NonNull INDArray input, @NonNull INDArray grad, INDArray output, Pooling2DConfig config){
        super(new INDArray[]{input, grad}, wrapOrNull(output), config);
    }

    @Override
    public double[] tArgs() {
        // Materialize the config default at ABI resolution, after callers can
        // supply an explicit epsilon through the public TArg API (DL4J does).
        if (config != null && config.getType() == Pooling2DType.PNORM) {
            if (tArguments.isEmpty()) addTArgument(config.getEps());
            else config.setEps(tArguments.get(0));
        }
        return super.tArgs();
    }

    @Override
    public Double getTArgument(int index) {
        tArgs();
        return super.getTArgument(index);
    }

    @Override
    public int numTArguments() {
        tArgs();
        return super.numTArguments();
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        tArgs();
        return super.propertiesForFunction();
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        tArgs();
    }

    public Pooling2DDerivative() {}


    @Override
    public String opName() {
         return super.opName() + "_bp";
    }

    @Override
    public String onnxName(){
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName(){
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        tArgs();
        SDVariable x = arg(0);
        SDVariable g = arg(1);
        SDVariable u = f1.get(0);

        if (config.getType() == Pooling2DType.AVG) {
            // avgpool2d_bp (convolutions_pooling2dBP.cpp:160-218, poolingMode==1) never reads `input` (only
            // `gradO`/`valO`), so it is a pure linear scatter of g; its own adjoint is the forward avgpool2d
            // operator (same closed form as AdaptiveAvgPooling2DBp).
            SDVariable dGrad = Pooling2D.sameDiffBuilder().sameDiff(sameDiff).inputs(new SDVariable[]{u})
                    .config(config).build().outputVariable();
            return Arrays.asList(sameDiff.zerosLike(x), dGrad);
        }

        if (config.getType() == Pooling2DType.PNORM) {
            return pnormSecondOrder(x, g, u, config);
        }

        // MAX: maxpool2d_bp (convolutions_pooling2dBP.cpp:78-158, poolingMode==0) recomputes the argmax of
        // each window from `input` and scatters g there; the scatter positions are a discrete selection of
        // input, so d(gradI)/d(input) is zero a.e. (same relu-family kink convention used throughout this
        // codebase). d(gradI)/dg is the adjoint "gather u at the same argmax positions" - computed via
        // maxModeDGrad below (im2col-based, since the argmax itself is never exposed as a tensor).
        SDVariable dGrad = maxModeDGrad(sameDiff, x, u, config);
        return Arrays.asList(sameDiff.zerosLike(x), dGrad);
    }

    private List<SDVariable> pnormSecondOrder(SDVariable x, SDVariable g, SDVariable u, Pooling2DConfig config) {
        // Per window: gradI_i = g * max(S,eps)^a * phi_i, S=sum |x|^p,
        // a=(1-p)/p and phi=sgn(x)|x|^(p-1). The clamp's derivative is zero
        // below eps. Pool/scatter are adjoints; neither requires concrete shapes.
        double p = (int) config.getExtra();
        double a = (1.0 - p) / p;
        long kProd = config.getKH() * config.getKW();

        Pooling2DConfig avgIncludeCfg = Pooling2DConfig.builder()
                .kH(config.getKH()).kW(config.getKW()).sH(config.getSH()).sW(config.getSW())
                .pH(config.getPH()).pW(config.getPW()).dH(config.getDH()).dW(config.getDW())
                .paddingMode(config.getPaddingMode()).isNHWC(config.isNHWC())
                .type(Pooling2DType.AVG).divisor(Divisor.INCLUDE_PADDING).build();

        SDVariable abs = sameDiff.math().abs(x);
        SDVariable sum = Pooling2D.sameDiffBuilder().sameDiff(sameDiff)
                .inputs(new SDVariable[]{sameDiff.math().pow(abs, p)})
                .config(avgIncludeCfg).build().outputVariable().mul((double) kProd);
        SDVariable floor = sameDiff.onesLike(sum).mul(config.getEps());
        SDVariable guarded = sameDiff.math().max(sum, floor);
        // A low-precision epsilon may round to zero. Native selects the zero
        // subgradient there; keep pow's input positive even in that branch.
        SDVariable positive = guarded.gt(0).castTo(x.dataType());
        SDVariable base = guarded.add(guarded.eq(0).castTo(x.dataType()));
        SDVariable scale = sameDiff.math().pow(base, a).mul(positive);
        SDVariable w = g.mul(scale);
        SDVariable b = Pooling2DDerivative.derivativeBuilder().sameDiff(sameDiff)
                .inputs(new SDVariable[]{x, w}).config(avgIncludeCfg).build().outputVariables()[0]
                .mul((double) kProd);
        SDVariable phi = sameDiff.math().sign(x).mul(sameDiff.math().pow(abs, p - 1.0));
        SDVariable phiPrime = p == 1.0 ? sameDiff.zerosLike(x)
                : sameDiff.math().pow(abs, p - 2.0).mul(p - 1.0);
        SDVariable c = Pooling2D.sameDiffBuilder().sameDiff(sameDiff).inputs(new SDVariable[]{phi.mul(u)})
                .config(avgIncludeCfg).build().outputVariable().mul((double) kProd);

        SDVariable dG = c.mul(scale);
        SDVariable active = sum.gt(floor).castTo(x.dataType()).mul(positive);
        SDVariable substitutedUpstream = g.mul(c).mul(sameDiff.math().pow(base, a - 1.0))
                .mul(active).mul(1.0 - p);
        SDVariable dXIndirect = Pooling2DDerivative.derivativeBuilder().sameDiff(sameDiff)
                .inputs(new SDVariable[]{x, substitutedUpstream}).config(avgIncludeCfg).build().outputVariables()[0]
                .mul((double) kProd).mul(phi);
        SDVariable dX = phiPrime.mul(b).mul(u).add(dXIndirect);
        return Arrays.asList(dX, dG);
    }

    /**
     * d(maxpool2d_bp)/d(grad): gathers u at the same per-window argmax positions that maxpool2d_bp's own
     * scatter used, reconstructed via im2col (always NCHW, so NHWC inputs are permuted in/out) since the
     * argmax itself is never exposed as a tensor by this codebase's max-pooling ops. Shared by
     * Pooling2DDerivative (MAX) and AdaptiveMaxPooling2DBp, whose native op delegates to the same
     * maxpool2d_bp with a kernel/stride derived from the input/output sizes.
     */
    static SDVariable maxModeDGrad(SameDiff sameDiff, SDVariable x, SDVariable u, Pooling2DConfig config) {
        boolean nhwc = config.isNHWC();
        SDVariable xNchw = nhwc ? sameDiff.permute(x, 0, 3, 1, 2) : x;
        SDVariable uNchw = nhwc ? sameDiff.permute(u, 0, 3, 1, 2) : u;

        Conv2DConfig im2colCfg = Conv2DConfig.builder()
                .kH(config.getKH()).kW(config.getKW()).sH(config.getSH()).sW(config.getSW())
                .pH(config.getPH()).pW(config.getPW()).dH(config.getDH()).dW(config.getDW())
                .paddingMode(config.getPaddingMode()).dataFormat(Conv2DConfig.NCHW).build();

        SDVariable columns = new Im2col(sameDiff, xNchw, im2colCfg).outputVariable();  // [bS,iC,kH,kW,oH,oW]
        SDVariable uColumns = new Im2col(sameDiff, uNchw, im2colCfg).outputVariable();

        Pooling2DConfig maxNchwCfg = Pooling2DConfig.builder()
                .kH(config.getKH()).kW(config.getKW()).sH(config.getSH()).sW(config.getSW())
                .pH(config.getPH()).pW(config.getPW()).dH(config.getDH()).dW(config.getDW())
                .paddingMode(config.getPaddingMode()).isNHWC(false).type(Pooling2DType.MAX).build();
        SDVariable maxOut = Pooling2D.sameDiffBuilder().sameDiff(sameDiff).inputs(new SDVariable[]{xNchw})
                .config(maxNchwCfg).build().outputVariable();  // [bS,iC,oH,oW]
        // expandDims (not reshape-with-literal-dims) because maxOut is a freshly built graph output: its
        // concrete shape is not resolved at doDiff-construction time, only at execution time.
        SDVariable maxOutBroadcast = sameDiff.expandDims(sameDiff.expandDims(maxOut, 2), 3);  // [bS,iC,1,1,oH,oW]

        SDVariable indicator = columns.eq(maxOutBroadcast).castTo(x.dataType());
        SDVariable dGradNchw = indicator.mul(uColumns).sum(false, 2, 3);  // sum over kH,kW -> [bS,iC,oH,oW]
        return nhwc ? sameDiff.permute(dGradNchw, 0, 2, 3, 1) : dGradNchw;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 2, "Expected 2 input data types for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }

}
