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
package org.nd4j.linalg.api.ops.custom;

import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

public class FusedBatchNorm extends DynamicCustomOp {

    public FusedBatchNorm() {}

    public FusedBatchNorm(@NonNull INDArray x, @NonNull INDArray scale, @NonNull INDArray offset,
                          int dataFormat, int isTraining,
                          INDArray yOut, INDArray batchMeanOut, INDArray batchMeanVar) {
        addInputArgument(x, scale, offset);
        addIArgument(dataFormat, isTraining);
        if (yOut != null && batchMeanOut != null && batchMeanVar != null) {
            addOutputArgument(yOut, batchMeanOut, batchMeanVar);
        }
    }

    public FusedBatchNorm(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable scale, @NonNull SDVariable offset,
                          @NonNull SDVariable dataFormat, @NonNull SDVariable isTraining) {
        super("", sameDiff, new SDVariable[]{x, scale, offset, dataFormat, isTraining});
    }

    public FusedBatchNorm(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable scale, @NonNull SDVariable offset,
                          int dataFormat, int isTraining) {
        super("", sameDiff, new SDVariable[]{x, scale, offset});
        addIArgument(dataFormat, isTraining);
    }

    @Override
    public String opName() {
        return "fused_batch_norm";
    }

    @Override
    public String[] tensorflowNames() {
        return new String[]{"FusedBatchNormV2","FusedBatchNormV3"};
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Use the new Tensorflow Importer instead. This method is now removed.");

    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        int n = args().length;
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        if(!dArguments.isEmpty()) {
            return Arrays.asList(dArguments.get(0),dArguments.get(0),dArguments.get(0));
        }
        // y, the batch mean and the batch variance share the type-promotion join of the floating input types, so
        // neither x nor the statistics are narrowed; the default floating point type when no input is floating.
        // Every input is converted to it (fusedBatchNorm.cpp)
        DataType outType = null;
        for (DataType dataType : inputDataTypes) {
            if (dataType.isFPType())
                outType = outType == null ? dataType : outType.resultType(dataType);
        }
        if (outType == null)
            outType = Nd4j.defaultFloatingPointType();
        return Arrays.asList(outType, outType, outType);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // fused_batch_norm (libnd4j/include/ops/declarable/generic/nn/fusedBatchNorm.cpp), training
        // mode: mean/var are computed from x itself over every axis except the channel axis
        // (restSize = total elements / numChannels), y = (x-mean)*rsqrt(var+eps)*scale + offset --
        // textbook batchnorm. Its backward is the standard closed form (e.g. cs231n "batchnorm
        // backward alt"): dOffset=sum(dY), dScale=sum(dY*xhat), dX=(scale*invStd/N)*(N*dY-dOffset-
        // xhat*dScale), all reductions over every axis except channel. Statistics and extents are
        // symbolic so placeholders and intermediate activations share the same derivative graph.
        // Inference uses the supplied mean/variance; training also differentiates the reported
        // mean and Bessel-corrected variance outputs.
        Preconditions.checkState(iArguments.size() >= 2,
                "FusedBatchNorm requires dataFormat and isTraining integer arguments");
        boolean dataFormatNCHW = iArguments.get(0) != 0;
        boolean training = iArguments.get(1) != 0;

        SDVariable x = arg(0);
        SDVariable scale = arg(1);
        SDVariable dY = f1.get(0);
        int channelAxis = dataFormatNCHW ? 1 : 3;
        long[] reduceAxes = dataFormatNCHW ? new long[]{0, 2, 3} : new long[]{0, 1, 2};
        SDVariable channels = sameDiff.sizeAt(x, channelAxis);
        SDVariable one = sameDiff.constant(1L);
        SDVariable bshape = dataFormatNCHW ? sameDiff.stack(0, one, channels, one, one)
                : sameDiff.stack(0, one, one, one, channels);
        SDVariable n = sameDiff.size(x).castTo(x.dataType()).div(channels.castTo(x.dataType()));

        double epsilon = (tArguments != null && !tArguments.isEmpty())
                ? Math.max(tArguments.get(0), 1.001e-5) : 0.001;
        SDVariable mean = training ? sameDiff.mean(x, true, reduceAxes) : arg(3).reshape(bshape);
        SDVariable xCentered = x.sub(mean);
        SDVariable varBiased = training ? sameDiff.mean(xCentered.mul(xCentered), true, reduceAxes)
                : arg(4).reshape(bshape);
        SDVariable invStd = sameDiff.math().sqrt(varBiased.add(epsilon)).rdiv(1.0);
        SDVariable xhat = xCentered.mul(invStd);
        SDVariable scaleB = scale.reshape(bshape);

        SDVariable dOffsetFull = sameDiff.sum(dY, true, reduceAxes);
        SDVariable dScaleFull = sameDiff.sum(dY.mul(xhat), true, reduceAxes);
        SDVariable dX = training ? scaleB.mul(invStd).div(n)
                .mul(dY.mul(n).sub(dOffsetFull).sub(xhat.mul(dScaleFull))) : dY.mul(scaleB).mul(invStd);
        if (training) {
            SDVariable denominator = sameDiff.math().max(n.sub(1.0), sameDiff.onesLike(n));
            dX = dX.add(f1.get(1).reshape(bshape).div(n))
                    .add(f1.get(2).reshape(bshape).mul(xCentered).mul(2.0).div(denominator));
        }

        List<SDVariable> result = new ArrayList<>();
        result.add(dX);
        result.add(dScaleFull.reshape(sameDiff.shape(scale)));
        result.add(dOffsetFull.reshape(sameDiff.shape(arg(2))));
        if (args().length > 3) {
            result.add(training ? sameDiff.zerosLike(arg(3))
                    : sameDiff.sum(dY.mul(scaleB).mul(invStd).neg(), false, reduceAxes).reshape(sameDiff.shape(arg(3))));
            result.add(training ? sameDiff.zerosLike(arg(4))
                    : sameDiff.sum(dY.mul(scaleB).mul(xCentered).mul(invStd).mul(invStd).mul(invStd).mul(-0.5),
                    false, reduceAxes).reshape(sameDiff.shape(arg(4))));
        }
        return result;
    }
}
