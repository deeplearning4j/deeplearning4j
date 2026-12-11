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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.List;

public abstract class BaseTransformStrictOp extends BaseTransformOp implements TransformStrictOp {

    public BaseTransformStrictOp(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2) {
        super(sameDiff, i_v1, i_v2);
    }

    public BaseTransformStrictOp(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, boolean inPlace) {
        super(sameDiff, i_v1, i_v2, inPlace);
    }

    public BaseTransformStrictOp(SameDiff sameDiff, SDVariable i_v, boolean inPlace) {
        super(sameDiff, i_v, inPlace);
    }

    public BaseTransformStrictOp(SameDiff sameDiff, SDVariable i_v, boolean inPlace, Object[] extraArgs) {
        super(sameDiff, i_v, inPlace, extraArgs);
    }

    public BaseTransformStrictOp(SameDiff sameDiff, SDVariable i_v, Object[] extraArgs) {
        super(sameDiff, i_v, extraArgs);
    }

    public BaseTransformStrictOp(INDArray x, INDArray z) {
        super(x, z);
    }

    public BaseTransformStrictOp() {
        super();
    }


    public BaseTransformStrictOp(INDArray x) {
        super(x);
    }

    @Override
    public Type getOpType() {
        return Type.TRANSFORM_STRICT;
    }

    @Override
    public Type opType() {
        return Type.TRANSFORM_STRICT;
    }

    @Override
    public DataType resultType() {
        if (this.x() != null && this.x().isR())
            return this.x().dataType();

        return Nd4j.defaultFloatingPointType();
    }

    @Override
    public DataType resultType(OpContext opContext) {
        if (opContext.getInputArray(0) != null && opContext.getInputArray(0).isR())
            return opContext.getInputArray(0).dataType();

        return Nd4j.defaultFloatingPointType();
    }


    @Override
    public boolean validateDataTypes(OpContext oc, boolean experimentalMode) {
        INDArray x = oc != null ? oc.getInputArray(0) : x();
        INDArray y = oc != null ? oc.getInputArray(1) : y();
        INDArray z = oc != null ? oc.getOutputArray(0) : z();

        if (!x.isR()) {
            // Native LegacyTransformStrictOp widened TRANSFORM_STRICT ops to accept ANY input and
            // output DataTypeUtils::pickFloatingType(in) (FLOAT for non-FP inputs). Honor any
            // custom op nativeOutputDataType when present, otherwise match pickFloatingType.
            DataType nativeDtype = nativeOutputDataType(Collections.singletonList(x.dataType()));
            DataType expectedDtype = (nativeDtype != null && nativeDtype.isFPType())
                    ? nativeDtype : Nd4j.defaultFloatingPointType();
            if (z != null)
                Preconditions.checkArgument(z.isR(),
                        "Op.Z must be one of floating types: expected=%s, z.datatype=%s for op %s",
                        expectedDtype, z.dataType(), getClass());
            return true;
        }

        if (y != null) {
            Preconditions.checkArgument(y.isR(), "Op.Y must be one of floating types: y.datatype=%s for op %s", y.dataType(), getClass());

            if (!experimentalMode)
                Preconditions.checkArgument(x.dataType() == y.dataType(), "Op.X must have same data type as Op.Y");
        }

        if (z != null)
            Preconditions.checkArgument(z.dataType() == x.dataType(), "Op.Z must have the same type as Op.X: x.datatype=%s, z.datatype=%s for op %s",
                    x.dataType(), z.dataType(), getClass());

        return true;
    }

    @Override
    public List<DataBuffer> calculateOutputShape() {
        if(x == null)
            return Collections.emptyList();
        List<DataBuffer> nativeShape = nativeOutputShape(x);
        if (nativeShape != null)
            return nativeShape;
        DataType outDtype = x.isR() ? x.dataType() : Nd4j.defaultFloatingPointType();
        if (x.isEmpty()) {
            return Collections.singletonList(Nd4j.createBuffer(
                    LongShapeDescriptor.emptyWithShape(x.shape(), outDtype).toShapeInfo()));
        }
        return Collections.singletonList(Nd4j.createBuffer(LongShapeDescriptor.fromShape(x.shape(), outDtype).toShapeInfo()));
    }

    @Override
    public List<DataBuffer> calculateOutputShape(OpContext oc) {
        List<DataBuffer> cached = getCachedOutputShapes(oc);
        if (cached != null) return cached;

        INDArray in0 = oc.getInputArray(0);
        if(in0 == null)
            return Collections.emptyList();
        // Defer to native's own shape/dtype decision (see BaseOp#nativeOutputShape) whenever it
        // can answer; fallback matches LegacyTransformStrictOp::calculateOutputShape
        // (DataTypeUtils::pickFloatingType(in)).
        List<DataBuffer> ret = nativeOutputShape(in0);
        if (ret == null) {
            DataType outDtype = in0.isR() ? in0.dataType() : Nd4j.defaultFloatingPointType();
            if (in0.isEmpty()) {
                // Preserve shape AND EMPTY bit (fromShape omits the EMPTY bit)
                ret = Collections.singletonList(Nd4j.createBuffer(
                        LongShapeDescriptor.emptyWithShape(in0.shape(), outDtype).toShapeInfo()));
            } else {
                ret = Collections.singletonList(Nd4j.createBuffer(
                        LongShapeDescriptor.fromShape(in0.shape(), outDtype).toShapeInfo()));
            }
        }
        setCachedOutputShapes(oc, ret);
        return ret;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 1, "Expected exactly 1 input datatype for %s, got input %s", getClass(), dataTypes);
        // Defer to native's own dtype decision (see BaseOp#nativeOutputDataType) whenever it can
        // answer; otherwise match LegacyTransformStrictOp::calculateOutputShape
        // (DataTypeUtils::pickFloatingType: FP unchanged, non-FP widened to defaultFloatingPointType).
        DataType nativeDtype = nativeOutputDataType(dataTypes);
        if (nativeDtype != null)
            return Collections.singletonList(nativeDtype);
        if (dataTypes.get(0).isFPType())
            return Collections.singletonList(dataTypes.get(0));
        return Collections.singletonList(Nd4j.defaultFloatingPointType());
    }
}
