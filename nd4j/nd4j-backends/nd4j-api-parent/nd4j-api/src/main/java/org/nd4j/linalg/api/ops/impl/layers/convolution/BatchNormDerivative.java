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
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.ValueInputDataTypes;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ListDiff;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;


@Slf4j
public class BatchNormDerivative extends BatchNorm {

    @Builder(builderMethodName = "derivativeBuilder")
    public BatchNormDerivative(SameDiff sameDiff, SDVariable[] inputFunctions, INDArray[] inputArrays,
                               INDArray[] outputArrays, boolean inPlace, boolean applyGamma,
                               boolean applyBeta, double epsilon, int[] axis) {
        super(sameDiff, inputFunctions, inputArrays, outputArrays, inPlace, applyGamma, applyBeta, epsilon, axis);
    }

    public BatchNormDerivative() {}


    @Override
    public String opName() {
        return "batchnorm_bp";
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op name found for " + opName());
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op name found for " + opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // batchnorm_bp (generic/nn/batchnorm.cpp:203-288), with xm:=x-m (broadcast), stdInv:=(v+eps)^-0.5,
        // N:=product of x's sizes along the reduced axes, Ninv:=1/N, all reductions keeping the reduced
        // axes at size 1 so they broadcast against x:
        //   gSum = sum_axes(g);  dLdB = gSum
        //   xmgSum = sum_axes(xm*g);  dLdG = xmgSum*stdInv
        //   dvdm = -Ninv*sum_axes(xm)
        //   dfdvScaled = -Ninv*xmgSum*stdInv^3
        //   dLdI = gamma * ( stdInv*(g - Ninv*gSum) + (xm+dvdm)*dfdvScaled )      [gamma=1 if !applyGamma]
        // dLdM and dLdV are hardcoded to 0 at the end of the native op regardless of any input (lines
        // 287-288), so any upstream gradient on those two outputs multiplies a constant-zero function and
        // is ignored below. gradI/dLdG/dLdB are each linear in g for fixed (x,m,v,gamma) but nonlinear in
        // (x,m,v,gamma); manual reverse-mode through the reconstructed forward steps above (mirroring the
        // native computation node for node, including its broadcast/reduce-sum pairs - reduce-sum's adjoint
        // is broadcast and vice versa) gives the formulas below. beta is never read by batchnorm_bp (dLdB
        // depends only on g), so dBeta is always zero.
        boolean applyGamma = isApplyGamma();
        boolean applyBeta = isApplyBeta();
        int n = args().length;
        SDVariable x = arg(0);
        SDVariable mean = arg(1);
        SDVariable variance = arg(2);
        SDVariable gamma = applyGamma ? arg(3) : null;
        SDVariable beta = applyBeta ? arg(applyGamma ? 4 : 3) : null;
        SDVariable g = arg(n - 1);

        SDVariable u = f1.get(0);
        SDVariable uG = applyGamma && f1.size() > 3 ? f1.get(3) : null;
        SDVariable uB = applyBeta && f1.size() > (applyGamma ? 4 : 3) ? f1.get(applyGamma ? 4 : 3) : null;

        // x/mean/variance/gamma/beta are the op's own forward data inputs; x is typically an
        // ARRAY output of an earlier layer in a real model, so every extent below is a graph
        // value from sizeAt/shape, never a static Java array. mean/variance/gamma/beta may
        // legally arrive at the native op's reduced rank (just the kept axis sizes) or at x's
        // full rank with 1s at the reduced axes (native's "keepUnitiesInShape"); normalize to the
        // latter so every broadcast below aligns on the correct axes regardless of which
        // convention the caller used, via an UNCONDITIONAL dynamic reshape - reshaping a tensor
        // to its own current shape is a no-op, so this needs no rank comparison at all (x's rank
        // is not fixed by this op's config: jaxis alone does not imply a total rank).
        int[] jaxis = getJaxis();
        long[] axesLong = new long[jaxis.length];
        SDVariable[] axisSizes = new SDVariable[jaxis.length];
        SDVariable keptSize = sameDiff.constant(1.0).castTo(x.dataType());
        for (int i = 0; i < jaxis.length; i++) {
            axesLong[i] = jaxis[i];
            axisSizes[i] = sameDiff.sizeAt(x, jaxis[i]);
            keptSize = keptSize.mul(axisSizes[i].castTo(x.dataType()));
        }
        // Native batchnorm axes are kept axes; reductions run over their complement.
        SDVariable rank = sameDiff.rank(x).castTo(DataType.INT64);
        SDVariable keptAxes = sameDiff.math().floorMod(sameDiff.constant(Nd4j.createFromArray(axesLong)), rank);
        SDVariable allAxes = sameDiff.range(sameDiff.constant(0L), rank, sameDiff.constant(1L), DataType.INT64);
        SDVariable reductionAxes = new ListDiff(sameDiff, allAxes, keptAxes).outputVariables()[0];
        SDVariable nInv = keptSize.div(sameDiff.size(x).castTo(x.dataType()));
        SDVariable negNInv = nInv.mul(-1.0);
        // fullShape = an all-ones vector the same length as x's (dynamic) rank, with the actual
        // dynamic size scattered in at each normalized axis - the broadcastable shape mean/
        // variance/gamma must reshape to, built without ever reading x's shape as a Java array.
        SDVariable fullShape = sameDiff.scatterUpdate(
                sameDiff.onesLike(sameDiff.shape(x), DataType.INT64),
                keptAxes, sameDiff.stack(0, axisSizes));
        mean = mean.reshape(fullShape);
        variance = variance.reshape(fullShape);
        if (applyGamma) {
            gamma = gamma.reshape(fullShape);
        }

        if (uG != null) {
            uG = uG.reshape(fullShape);
        }
        if (uB != null) {
            uB = uB.reshape(fullShape);
        }

        // ---- forward recompute (needed by the reverse pass below) ----
        SDVariable xm = x.sub(mean);
        SDVariable stdInv = sameDiff.math().pow(variance.add(getEpsilon()), -0.5);
        SDVariable xmg = xm.mul(g);
        SDVariable xmgSum = sameDiff.math().sum(xmg, reductionAxes, true);
        SDVariable dfdvScaled = xmgSum.mul(sameDiff.math().pow(stdInv, 3.0)).mul(negNInv);
        SDVariable inner = g.sub(sameDiff.math().sum(g, reductionAxes, true).mul(nInv));
        SDVariable tmp = xm.add(sameDiff.math().sum(xm, reductionAxes, true).mul(negNInv));

        // ---- reverse pass ----
        SDVariable g11 = applyGamma ? u.mul(gamma) : u;                              // d(dLdIPre)   [full]
        SDVariable dGamma = null;
        if (applyGamma) {
            SDVariable dLdIPre = stdInv.mul(inner).add(tmp.mul(dfdvScaled));
            dGamma = sameDiff.math().sum(u.mul(dLdIPre), reductionAxes, true);                              // d(gamma)     [reduced]
        }

        SDVariable gTmp = g11.mul(dfdvScaled);                                       // d(tmp)       [full]
        SDVariable g8 = sameDiff.math().sum(g11.mul(tmp), reductionAxes, true);                            // d(dfdvScaled)[reduced]

        SDVariable g1A = gTmp;                                                       // d(xm) via tmp[full]
        SDVariable g9 = sameDiff.math().sum(gTmp, reductionAxes, true);                                    // d(dvdm)      [reduced]
        SDVariable g1B = g9.mul(negNInv);                                           // d(xm) via dvdm[bcast]

        SDVariable g6 = g8.mul(sameDiff.math().pow(stdInv, 3.0)).mul(negNInv);        // d(xmgSum) part[reduced]
        SDVariable g2 = g8.mul(xmgSum).mul(nInv.mul(-3.0)).mul(sameDiff.math().pow(stdInv, 2.0)); // d(stdInv) part
        if (uG != null) {
            g6 = g6.add(uG.mul(stdInv));
            g2 = g2.add(uG.mul(xmgSum));
        }

        SDVariable g1C = g6.mul(g);                                                  // d(xm) via xmgSum[bcast]
        SDVariable gGFromXmgSum = g6.mul(xm);                                        // d(g) via xmgSum  [bcast]

        SDVariable gInner = g11.mul(stdInv);                                         // d(inner)      [full]
        g2 = g2.add(sameDiff.math().sum(g11.mul(inner), reductionAxes, true));                             // d(stdInv) from part1

        SDVariable gGFromInner = gInner;                                             // d(g) via inner
        SDVariable g3 = sameDiff.math().sum(gInner, reductionAxes, true).mul(negNInv);                     // d(gSum)       [reduced]
        if (uB != null) {
            g3 = g3.add(uB);
        }
        SDVariable gGFromGSum = g3;                                                  // d(g) via gSum [bcast]

        SDVariable dX = g1A.add(g1B).add(g1C);
        SDVariable dMean = sameDiff.math().sum(dX, reductionAxes, true).mul(-1.0);
        SDVariable dVariance = g2.mul(-0.5).mul(sameDiff.math().pow(variance.add(getEpsilon()), -1.5));
        SDVariable dG = gGFromXmgSum.add(gGFromInner).add(gGFromGSum);

        // dMean/dVariance/dGamma were computed at x's full (broadcastable) rank; reshape back to
        // whichever shape the corresponding input actually arrived at - unconditionally, via
        // sd.shape() on the op's own original argument (a no-op if it was already full-rank), so
        // this needs no rank comparison and works whether or not that argument's shape is
        // statically known.
        dMean = dMean.reshape(sameDiff.shape(arg(1)));
        dVariance = dVariance.reshape(sameDiff.shape(arg(2)));
        if (applyGamma) {
            dGamma = dGamma.reshape(sameDiff.shape(arg(3)));
        }

        List<SDVariable> ret = new ArrayList<>();
        ret.add(dX);
        ret.add(dMean);
        ret.add(dVariance);
        if (applyGamma) {
            ret.add(dGamma);
        }
        if (applyBeta) {
            ret.add(sameDiff.zerosLike(beta));
        }
        ret.add(dG);
        return ret;
    }

    /**
     * batchnorm_bp returns dL/dInput, dL/dMean and dL/dVariance, plus dL/dGamma and dL/dBeta when they are applied:
     * one gradient per forward input.
     */
    @Override
    public int getNumOutputs() {
        return 3 + (isApplyGamma() ? 1 : 0) + (isApplyBeta() ? 1 : 0);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        // Inputs are [input, mean, variance, gamma?, beta?, dL/dOut]
        int numOutputs = getNumOutputs();
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == numOutputs + 1,
                "Expected %s input datatypes for %s with applyGamma=%s and applyBeta=%s, got %s",
                numOutputs + 1, getClass(), isApplyGamma(), isApplyBeta(), inputDataTypes);
        // the input's own type when it is floating, otherwise the join of the other floating inputs: native converts
        // every input to it (batchnorm.cpp)
        DataType outputType = ValueInputDataTypes.keyedOrJoinOfFloating(inputDataTypes.get(0), inputDataTypes);
        return new ArrayList<>(Collections.nCopies(numOutputs, outputType));
    }

}
