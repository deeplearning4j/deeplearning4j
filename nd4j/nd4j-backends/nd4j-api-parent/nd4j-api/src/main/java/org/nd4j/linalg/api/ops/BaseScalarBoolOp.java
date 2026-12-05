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

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.util.SameDiffUtils;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.ScalarKernelOperands;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.List;

@Slf4j
public abstract class BaseScalarBoolOp extends BaseOp implements ScalarOp {

    /**
     * Helper method to safely close existing scalarValue before creating a new one.
     * This prevents DataBuffer memory leaks.
     */
    protected void closeScalarValue() {
        if (this.scalarValue != null) {
            try {
                this.scalarValue.close();
            } catch (Exception e) {
                // Ignore close errors
            }
            this.scalarValue = null;
        }
    }

    public BaseScalarBoolOp() {}

    /**
     * The scalar operand for a value: stored in x's type, unless x's type cannot hold a value of
     * a higher category (a fractional value against an integer x), so the comparison keeps it.
     */
    private static INDArray createScalarOperand(DataType x, Number value) {
        return Nd4j.scalar(ScalarKernelOperands.scalarStorageType(x, null, value), value);
    }

    public BaseScalarBoolOp(INDArray x, INDArray y, INDArray z, Number num) {
        super(x, y, z);
        closeScalarValue();
        this.scalarValue = createScalarOperand(x.dataType(), num);
    }

    public BaseScalarBoolOp(INDArray x, Number num) {
        super(x);
        closeScalarValue();
        this.scalarValue = createScalarOperand(x.dataType(), num);
    }

    public BaseScalarBoolOp(INDArray x, INDArray z, Number set) {
        super(x, null, z);
        closeScalarValue();
        this.scalarValue = createScalarOperand(x.dataType(), set);
    }




    public BaseScalarBoolOp(SameDiff sameDiff, SDVariable i_v, Number scalar) {
        this(sameDiff,i_v,scalar,false,null);
    }

    public BaseScalarBoolOp(SameDiff sameDiff, SDVariable i_v, Number scalar, boolean inPlace) {
        this(sameDiff,i_v,scalar,inPlace,null);
    }

    public BaseScalarBoolOp(SameDiff sameDiff,
                            SDVariable i_v,
                            Number scalar,
                            boolean inPlace,
                            Object[] extraArgs) {
        super(sameDiff,inPlace,extraArgs);
        if (i_v != null) {
            closeScalarValue();
            this.scalarValue = createScalarOperand(i_v.dataType(), scalar);
            this.xVertexId = i_v.name();
            sameDiff.addArgsFor(new String[]{xVertexId},this);
            SameDiffUtils.validateDifferentialFunctionSameDiff(sameDiff, i_v, this);
        } else {
            throw new IllegalArgumentException("Input not null variable.");
        }

    }


    public BaseScalarBoolOp(SameDiff sameDiff,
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
        if(x == null)
            return Collections.emptyList();
        LongShapeDescriptor desc = x.isEmpty() ? LongShapeDescriptor.emptyWithShape(x.shape(),x.dataType()) :
                LongShapeDescriptor.fromShape(x.shape(), DataType.BOOL);
        //Calculate reduction shape. Note that reduction on scalar - returns a scalar
        List<DataBuffer> ret = Collections.singletonList(Nd4j.createBuffer(desc.toShapeInfo()));
        setCachedOutputShapes(oc, ret);
        return ret;
    }

    @Override
    public Type opType() {
        return Type.SCALAR_BOOL;
    }

    @Override
    public void setScalar(Number scalar) {
        closeScalarValue();
        this.scalarValue = x == null ? Nd4j.scalar(scalar) : createScalarOperand(x.dataType(), scalar);
    }

    @Override
    public void setScalar(INDArray scalar){
        closeScalarValue();
        this.scalarValue = scalar;
    }

    @Override
    public INDArray scalar() {
        // The scalar op's contract, as in BaseScalarOp: a scalar set with setY is the scalar. It is not
        // conditional on scalarValue being unset. This op's constructors store the scalar's value in x's
        // own type when x holds it (createScalarOperand), so a later setY with a different type is the
        // caller widening the operand; honouring the stale scalarValue instead narrowed it (INT 0 stayed
        // 0 instead of the DOUBLE 0.5 it was set to). Widening the type is always allowed.
        if (y() != null && y().isScalar())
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
        return Type.SCALAR_BOOL;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        //All scalar bool ops: output type is always bool
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 1, "Expected exactly 1 input datatype for %s, got input %s", getClass(), dataTypes);
        return Collections.singletonList(DataType.BOOL);
    }
}
