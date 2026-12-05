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

package org.nd4j.linalg.api.ops;

import lombok.NoArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import lombok.val;
import onnx.Onnx;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.util.SameDiffUtils;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Broadcast;
import org.nd4j.linalg.factory.Nd4j;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

@NoArgsConstructor
@Slf4j
public abstract class BaseBroadcastBoolOp extends BaseOp implements BroadcastOp {
    protected long[] dimension;


    public BaseBroadcastBoolOp(SameDiff sameDiff,
                               SDVariable i_v1,
                               SDVariable i_v2,
                               long[] dimension) {
        this(sameDiff, i_v1, i_v2, false, dimension);
    }

    public BaseBroadcastBoolOp(SameDiff sameDiff,
                               SDVariable i_v1,
                               SDVariable i_v2,
                               boolean inPlace,
                               long[] dimension) {
        // y is a graph input, not a kernel parameter (see BaseTransformOp).
        super(sameDiff, inPlace, null);
        if (i_v1 != null && i_v2 != null) {
            this.sameDiff = sameDiff;
            this.inPlace = inPlace;
            this.dimension = dimension;
            sameDiff.addArgsFor(new SDVariable[]{i_v1,i_v2},this);

        } else {
            throw new IllegalArgumentException("Input not null variables.");
        }
    }

    public BaseBroadcastBoolOp(SameDiff sameDiff) {
        this.sameDiff = sameDiff;
    }

    public BaseBroadcastBoolOp(SameDiff sameDiff,
                               SDVariable i_v1,
                               SDVariable i_v2,
                               long[] dimension,
                               Object[] extraArgs) {
        super(sameDiff, extraArgs);
        this.dimension = dimension;
        if (i_v1 != null && i_v2 != null) {
            this.sameDiff = sameDiff;
            sameDiff.addArgsFor(new SDVariable[]{i_v1,i_v2},this);

        } else {
            throw new IllegalArgumentException("Input not null variables.");
        }


    }


    public BaseBroadcastBoolOp(SameDiff sameDiff, SDVariable i_v, long[] dimension, boolean inPlace) {
        this(sameDiff, i_v, i_v.getShape(), inPlace, dimension, null);
    }

    public BaseBroadcastBoolOp(SameDiff sameDiff,
                               SDVariable i_v,
                               long[] shape,
                               boolean inPlace,
                               long[] dimension,
                               Object[] extraArgs) {
        super(sameDiff, inPlace, extraArgs);
        this.dimension = dimension;
        if (i_v != null) {
            SameDiffUtils.validateDifferentialFunctionSameDiff(sameDiff, i_v, this);
            sameDiff.addArgsFor(new SDVariable[]{i_v},this);


        } else {
            throw new IllegalArgumentException("Input not null variable.");
        }


    }


    public BaseBroadcastBoolOp(SameDiff sameDiff,
                               SDVariable i_v,
                               long[] dimension,
                               Object[] extraArgs) {
        this(sameDiff, i_v, i_v.getShape(), false, dimension, extraArgs);
    }

    public BaseBroadcastBoolOp(INDArray x, INDArray y, INDArray z, long... dimension) {
        super(x, y, z);
        Broadcast.validateBroadcastDims(x,y,z, dimension);

        // setDimension() keeps dimension/dimensions/dimensionz synchronized through the same
        // normalizing path context-aware execution uses, as BaseBroadcastOp does.
        setDimension(dimension);
    }

    @Override
    public Type opType() {
        return Type.BROADCAST;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 2,
                "Expected 2 input data types for %s, got %s", getClass(), inputDataTypes);
        Preconditions.checkState(inputDataTypes.get(0) == inputDataTypes.get(1),
                "Boolean broadcast requires matching input data types, got %s", inputDataTypes);
        return Collections.singletonList(DataType.BOOL);
    }

    /**
     * Calculate the output shape for this op
     *
     * @return
     */
    @Override
    public List<DataBuffer> calculateOutputShape() {
        return calculateOutputShape(null);
    }

    /**
     * Calculate the output shape for this op from the context's inputs when a context is given
     * (the graph-execution path), else from the op's own x/y fields. InferenceSession always
     * calls this overload; the base {@code DifferentialFunction} implementation throws.
     */
    @Override
    public List<DataBuffer> calculateOutputShape(OpContext oc) {
        List<DataBuffer> cached = getCachedOutputShapes(oc);
        if (cached != null) return cached;

        INDArray inX = oc != null ? oc.getInputArray(0) : x;
        INDArray inY = oc != null ? (oc.numInputArguments() > 1 ? oc.getInputArray(1) : null) : y;
        if(inX == null || inY == null)
            return Collections.emptyList();

        List<DataBuffer> ret = Collections.singletonList(Nd4j.createBuffer(LongShapeDescriptor
                .fromShape(Shape.broadcastOutputShape(inX.shape(), inY.shape()), DataType.BOOL)
                .toShapeInfo()));
        setCachedOutputShapes(oc, ret);
        return ret;
    }


    @Override
    public long[] getDimension() {
        if (dimension == null && x != null && y != null) {
            return Shape.getBroadcastDimensions(x.shape(), y.shape());
        }
        return dimension;
    }

    @Override
    public long[] getDimension(OpContext context) {
        if (context == null || dimension != null) {
            return getDimension();
        }
        INDArray input = context.getInputArray(0);
        INDArray broadcast = context.getInputArray(1);
        Preconditions.checkState(input != null && broadcast != null, "Broadcast execution requires X and Y arrays");
        return Shape.getBroadcastDimensions(input.shape(), broadcast.shape());
    }


    @Override
    public void setDimension(long... dimension) {
        if (x != null) {
            // Reject invalid updates before replacing the op's existing definition.
            Broadcast.normalizeBroadcastDimensions(x.rank(), dimension);
        }
        this.dimension = dimension == null ? null : dimension.clone();
        // A symbolic/context-only op has no input rank yet. Materialize at validation instead.
        if (x != null) {
            updateDimensions(x.rank(), getDimension());
        }
    }

    // The broadcast axes the kernel reads (dimensions / dimensionz). A graph-built op only has
    // `dimension` until validation, so without this the native call received no axes: a NULL
    // dimension pointer eagerly and a whole-array TAD in LegacyBroadcastOp.
    private void updateDimensions(int rank, long[] axes) {
        long[] normalized = Broadcast.normalizeBroadcastDimensions(rank, axes);
        if (!Arrays.equals(dimensions, normalized)) {
            dimensions = normalized;
            dimensionz = Shape.ndArrayDimFromLong(normalized);
        }
    }


    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
    }



    @Override
    public void initFromOnnx(Onnx.NodeProto node, SameDiff initWith, Map<String, Onnx.AttributeProto> attributesForNode, Onnx.GraphProto graph) {

    }

    @Override
    public boolean validateDataTypes(boolean experimentalMode) {
        return validateDataTypes(null, experimentalMode);
    }

    @Override
    public boolean validateDataTypes(OpContext context, boolean experimentalMode) {
        // BroadcastOp's BROADCAST_BOOL check: matching X/Y types and a BOOL Z.
        BroadcastOp.super.validateDataTypes(context, experimentalMode);
        INDArray input = context == null ? x() : context.getInputArray(0);
        updateDimensions(input.rank(), getDimension(context));
        return true;
    }

    @Override
    public Type getOpType() {
        return Type.BROADCAST_BOOL;
    }
}
