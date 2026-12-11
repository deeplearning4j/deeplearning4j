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

package org.nd4j.linalg.api.ops.impl.image;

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

import java.util.Collections;
import java.util.List;
import java.util.Map;

public class ExtractImagePatches extends DynamicCustomOp {

    private int[] kSizes;
    private int[] strides;
    private int[] rates;
    private boolean isSameMode;

    public ExtractImagePatches(){ }

    public ExtractImagePatches(@NonNull SameDiff samediff, @NonNull SDVariable input,
                               int kH, int kW, int sH, int sW, int rH, int rW,
                               boolean sameMode) {
        this(samediff, input, new int[]{kH, kW}, new int[]{sH, sW}, new int[]{rH,rW}, sameMode);

    }
    public ExtractImagePatches(@NonNull SameDiff samediff, @NonNull SDVariable input, @NonNull int[] kSizes,
                               @NonNull int[] strides, @NonNull int[] rates, boolean sameMode){
        super(samediff, input);
        Preconditions.checkState(kSizes.length == 2, "Expected exactly 2 kernel sizes, got %s", kSizes);
        Preconditions.checkState(strides.length == 2, "Expected exactly 2 strides, got %s", strides);
        Preconditions.checkState(rates.length == 2, "Expected exactly 2 rate values, got %s", rates);
        this.kSizes = kSizes;
        this.strides = strides;
        this.rates = rates;
        this.isSameMode = sameMode;
        addArgs();
    }

    public ExtractImagePatches(@NonNull INDArray input, @NonNull int[] kSizes,
                               @NonNull int[] strides, @NonNull int[] rates, boolean sameMode){
        super(new INDArray[]{input}, null);
        Preconditions.checkState(kSizes.length == 2, "Expected exactly 2 kernel sizes, got %s", kSizes);
        Preconditions.checkState(strides.length == 2, "Expected exactly 2 strides, got %s", strides);
        Preconditions.checkState(rates.length == 2, "Expected exactly 2 rate values, got %s", rates);
        this.kSizes = kSizes;
        this.strides = strides;
        this.rates = rates;
        this.isSameMode = sameMode;
        addArgs();
    }

    public ExtractImagePatches(INDArray input, int kH, int kW, int sH, int sW, int rH,  int rW, boolean sameMode) {
        this(input, new int[]{kH, kW}, new int[]{sH, sW}, new int[]{rH, rW}, sameMode);
    }


    @Override
    public String opName() {
        return "extract_image_patches";
    }

    @Override
    public String tensorflowName() {
        return "ExtractImagePatches";
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        //TF includes redundant leading and training 1s for kSizes, strides, rates (positions 0/3)
        kSizes = parseIntList(attributesForNode.get("ksizes").getList());
        strides = parseIntList(attributesForNode.get("strides").getList());
        rates = parseIntList(attributesForNode.get("rates").getList());
        String s = attributesForNode.get("padding").getS().toStringUtf8();
        isSameMode = s.equalsIgnoreCase("SAME");
        addArgs();
    }

    protected void addArgs() {
        iArguments.clear();
        addIArgument(kSizes);
        addIArgument(strides);
        addIArgument(rates);
        addIArgument(isSameMode ? 1 : 0);
        addIArgument();
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (iArguments.size() >= 7) {
            this.kSizes = new int[]{iArguments.get(0).intValue(), iArguments.get(1).intValue()};
            this.strides = new int[]{iArguments.get(2).intValue(), iArguments.get(3).intValue()};
            this.rates = new int[]{iArguments.get(4).intValue(), iArguments.get(5).intValue()};
            this.isSameMode = iArguments.get(6) != 0;
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        if (kSizes == null) {
            configureFromArguments();
        }
        // extract_image_patches (libnd4j/include/ops/declarable/helpers/cpu/extract_patches.cpp) is a
        // strided, dilated patch extraction (im2col in NHWC): output[b,i,j,kh,kw,c] =
        // input[b, i*sH+kh*rH, j*sW+kw*rW, c], with (kh,kw,c) flattened kh-major into the last axis. This
        // is a pure index remap (no interpolation), so its adjoint is a pure scatter-add, built the same
        // way GridSample's adjoint is: a gatherNd-style index tensor (here depth-3: batch, row, col,
        // leaving the channel axis whole) reused for both the conceptual forward gather and the backward
        // scatterNdAdd. batch/outH/outW are read dynamically (sizeAt) rather than via getShape() --
        // input/dOut are genuine activations in general (SDVariable.getShape() returns null
        // unconditionally for VariableType.ARRAY) -- so this no longer goes through Col2Im at all (Col2Im's
        // own native op needs a statically-known output image size, which outH/outW are not: they are
        // computed from the input's size, not free-standing op config, unlike Resize's height/width).
        // kH/kW/sH/sW/rH/rW stay static Java ints: they are genuine op config (kSizes/strides/rates),
        // never read from an activation's shape.
        // SAME mode shifts every window by TF's leading pad (max(0, (out-1)*s + kEff - in) / 2) and
        // zero-fills taps outside the image; this index tensor has no masking for those pad taps, so
        // SAME is not built here (same "clean default only" precedent as ResizeNearestNeighbor/Svd).
        Preconditions.checkState(!isSameMode,
                "ExtractImagePatches gradient currently supports only VALID mode (isSameMode=false); SAME "
                        + "mode's out-of-image pad taps need a masked scatter this gradient does not build");
        SDVariable input = arg(0);
        SDVariable dOut = f1.get(0);
        int kH = kSizes[0];
        int kW = kSizes[1];
        int sH = strides[0];
        int sW = strides[1];
        int rH = rates[0];
        int rW = rates[1];

        SDVariable batchV = sameDiff.sizeAt(input, 0).castTo(DataType.INT64);
        SDVariable cV = sameDiff.sizeAt(input, 3).castTo(DataType.INT64);
        SDVariable outHV = sameDiff.sizeAt(dOut, 1).castTo(DataType.INT64);
        SDVariable outWV = sameDiff.sizeAt(dOut, 2).castTo(DataType.INT64);

        SDVariable iIdx = sameDiff.range(sameDiff.constant(0.0), outHV.castTo(DataType.DOUBLE),
                sameDiff.constant(1.0), DataType.DOUBLE).reshape(-1, 1);
        SDVariable khIdx = sameDiff.range(0.0, (double) kH, 1.0, DataType.DOUBLE).reshape(1, kH);
        SDVariable rowIdx = iIdx.mul((double) sH).add(khIdx.mul((double) rH)); // [outH, kH]

        SDVariable jIdx = sameDiff.range(sameDiff.constant(0.0), outWV.castTo(DataType.DOUBLE),
                sameDiff.constant(1.0), DataType.DOUBLE).reshape(-1, 1);
        SDVariable kwIdx = sameDiff.range(0.0, (double) kW, 1.0, DataType.DOUBLE).reshape(1, kW);
        SDVariable colIdx = jIdx.mul((double) sW).add(kwIdx.mul((double) rW)); // [outW, kW]

        SDVariable batchIdxVec = sameDiff.range(sameDiff.constant(0.0), batchV.castTo(DataType.DOUBLE),
                sameDiff.constant(1.0), DataType.DOUBLE);

        SDVariable rowIdx5 = rowIdx.reshape(1, -1, 1, kH, 1);
        SDVariable colIdx5 = colIdx.reshape(1, 1, -1, 1, kW);
        SDVariable batchIdx5 = batchIdxVec.reshape(-1, 1, 1, 1, 1);
        SDVariable zeroCanvas = batchIdx5.mul(0.0).add(rowIdx5.mul(0.0)).add(colIdx5.mul(0.0));
        SDVariable indices = sameDiff.stack(5, batchIdx5.add(zeroCanvas), rowIdx5.add(zeroCanvas),
                colIdx5.add(zeroCanvas)).castTo(DataType.INT32); // [batch,outH,outW,kH,kW,3]

        SDVariable dOut6Shape = sameDiff.concat(0, batchV.reshape(1), outHV.reshape(1), outWV.reshape(1),
                sameDiff.constant(Nd4j.scalar((long) kH)).reshape(1),
                sameDiff.constant(Nd4j.scalar((long) kW)).reshape(1),
                cV.reshape(1));
        SDVariable dOut6 = dOut.reshape(dOut6Shape); // [batch, outH, outW, kH, kW, c]

        SDVariable dInput = sameDiff.scatterNdAdd(sameDiff.zerosLike(input), indices, dOut6);
        return Collections.singletonList(dInput);
    }

    @Override
    public int getNumOutputs(){
        return 1;
    }

    private static int[] parseIntList(AttrValue.ListValue ilist){
        //TF includes redundant leading and training 1s for kSizes, strides, rates (positions 0/3)
        return new int[]{(int)ilist.getI(1), (int)ilist.getI(2)};
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 1, "Expected exactly 1 input datatypes for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
