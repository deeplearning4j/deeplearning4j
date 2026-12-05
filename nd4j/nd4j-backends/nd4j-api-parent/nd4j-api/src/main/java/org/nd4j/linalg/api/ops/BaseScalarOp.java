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

import lombok.NonNull;
import lombok.extern.slf4j.Slf4j;
import lombok.val;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.util.SameDiffUtils;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.ScalarKernelOperands;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

@Slf4j
public abstract class BaseScalarOp extends BaseOp implements ScalarOp {

    /**
     * Helper method to safely close existing scalarValue before creating a new one.
     * This prevents DataBuffer memory leaks.
     */
    protected void closeScalarValue() {
        if (this.scalarValue != null) {
            try {
                // Only call close() on the NDArray - it internally handles closing the data buffer.
                // Previously we were calling data().close() AND close(), which caused double-free
                // in native memory. This accumulated memory corruption would cause crashes after
                // many iterations (e.g., ~35 forward passes in memory leak testing).
                this.scalarValue.close();
            } catch (Exception e) {
                // Ignore close errors
            }
            this.scalarValue = null;
        }
    }

    /**
     * Public cleanup method to release scalar value resources when operation is no longer needed.
     * This helps prevent DataBuffer memory leaks from cached scalar values.
     */
    public void closeScalar() {
        closeScalarValue();
    }

    /**
     * Create a scalar value outside of any workspace scope.
     * Scalars are small constant values that should not be workspace-managed,
     * as they may outlive the workspace scope and cause "leaked workspace pointer" errors.
     */
    private static INDArray createDetachedScalar(DataType dataType, Number value) {
        try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
            return Nd4j.scalar(dataType, value);
        }
    }

    public BaseScalarOp() {
        closeScalarValue();
        // Don't allocate scalar during no-arg construction - this is used for prototype instances
        // cached in DifferentialFunctionClassHolder.OP_NAME_MAP which persist for JVM lifetime.
        // Scalar will be lazily allocated when actually needed via scalar() method.
        this.scalarValue = null;
    }

    /**
     * The scalar operand for a value: stored in the type the op computes in, unless x's type
     * does not hold the value exactly (fractional or out of range), which stores it as DOUBLE
     * ({@link ScalarKernelOperands#scalarStorageType}).
     */
    private static INDArray createScalarOperand(INDArray x, INDArray z, Number value) {
        return createDetachedScalar(
                ScalarKernelOperands.scalarStorageType(x.dataType(), z == null ? null : z.dataType(), value), value);
    }

    public BaseScalarOp(INDArray x, INDArray y, INDArray z, Number num) {
        super(x, y, z);
        if (x.isCompressed())
            Nd4j.getCompressor().decompressi(x);

        closeScalarValue();
        this.scalarValue = createScalarOperand(x, z, num);

    }

    public BaseScalarOp(INDArray x, Number num) {
        super(x);
        if (x.isCompressed())
            Nd4j.getCompressor().decompressi(x);

        closeScalarValue();
        this.scalarValue = createScalarOperand(x, null, num);


    }
    public BaseScalarOp(INDArray x, INDArray z, Number set) {
        super(x, null, z);
        if (x.isCompressed())
            Nd4j.getCompressor().decompressi(x);

        closeScalarValue();
        this.scalarValue = createScalarOperand(x, z, set);

    }




    public BaseScalarOp(SameDiff sameDiff,SDVariable i_v,Number scalar) {
        this(sameDiff,i_v,scalar,false,null);
    }

    public BaseScalarOp(SameDiff sameDiff,SDVariable i_v,Number scalar,boolean inPlace) {
        this(sameDiff,i_v,scalar,inPlace,null);
    }

    public BaseScalarOp(SameDiff sameDiff,
                        @NonNull SDVariable i_v,
                        Number scalar,
                        boolean inPlace,
                        Object[] extraArgs) {
        super(sameDiff,inPlace,extraArgs);
        closeScalarValue();
        this.scalarValue = createDetachedScalar(
                ScalarKernelOperands.scalarStorageType(i_v.dataType(), null, scalar), scalar);
        this.xVertexId = i_v.name();
        sameDiff.addArgsFor(new String[]{xVertexId},this);
        SameDiffUtils.validateDifferentialFunctionSameDiff(sameDiff, i_v, this);
    }


    public BaseScalarOp(SameDiff sameDiff,
                        SDVariable i_v,
                        Number scalar,
                        Object[] extraArgs) {
        this(sameDiff,i_v,scalar,false,extraArgs);
    }



    @Override
    public INDArray z() {
        return z;
    }


    @Override
    public List<DataBuffer> calculateOutputShape() {
        return calculateOutputShape(null);
    }

    @Override
    public List<DataBuffer> calculateOutputShape(OpContext oc) {
        List<DataBuffer> cached = getCachedOutputShapes(oc);
        if (cached != null) return cached;

        INDArray x = oc != null ? oc.getInputArray(0) : x();

        val ret = new ArrayList<DataBuffer>(1);

        long[] s;
        if(x != null) {
            s = x.shape();
        } else {
            s = arg().getShape();
        }

        val aT = x != null ? x.dataType() : arg().dataType();
        // A scalar input (a graph op's second argument) takes part in the output type. A scalar
        // value takes x's type, as calculateOutputDataTypes declares, whichever type stores it: a
        // fractional value against an integer x is stored in a floating type.
        INDArray scalarInput = oc != null && oc.numInputArguments() > 1 ? oc.getInputArray(1) : null;
        val outputType = scalarInput != null ? Shape.pickPairwiseDataType(aT, scalarInput.dataType()) : aT;

        LongShapeDescriptor desc = LongShapeDescriptor.fromShape(s, outputType);
        ret.add(Nd4j.createBuffer(desc.toShapeInfo()));
        setCachedOutputShapes(oc, ret);
        return ret;
    }

    @Override
    public Type opType() {
        return Type.SCALAR;
    }

    @Override
    public void setScalar(Number scalar) {
        closeScalarValue();
        this.scalarValue = createScalarOperand(x, z, scalar);
    }

    @Override
    public void setScalar(INDArray scalar){
        closeScalarValue();
        this.scalarValue = (scalar != null && scalar.isAttached()) ? scalar.detach() : scalar;
    }

    @Override
    public INDArray scalar() {
        if(y() != null && y().isScalar())
            return y();
        return scalarValue;
    }

    @Override
    public long[] getDimension() {
        return dimensions;
    }

    @Override
    public void setDimension(long... dimension) {
        defineDimensions(dimension);
    }

    @Override
    public boolean validateDataTypes(boolean experimentalMode) {
        return validateDataTypes(null, experimentalMode);
    }

    @Override
    public Type getOpType() {
        return Type.SCALAR;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        //All scalar ops: output type is same as input type
        Preconditions.checkState(dataTypes != null && dataTypes.size() >= 1, "Expected 1 or more input datatype %s, got input %s", getClass(), dataTypes);
        return Collections.singletonList(dataTypes.get(0));
    }

}
