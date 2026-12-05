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
        return this.x().dataType();
    }

    @Override
    public DataType resultType(OpContext opContext) {
        return opContext.getInputArray(0).dataType();
    }


    @Override
    public boolean validateDataTypes(OpContext oc, boolean experimentalMode) {
        INDArray x = oc != null ? oc.getInputArray(0) : x();
        INDArray y = oc != null ? oc.getInputArray(1) : y();
        INDArray z = oc != null ? oc.getOutputArray(0) : z();

        if (!x.isR()) {
            // Some "strict" ops (e.g. log1p, tanh) declare setAllowedInputTypes(ANY) and widen a
            // non-floating input to a floating output natively; defer to that contract -- the same
            // way calculateOutputDataTypes() does -- instead of unconditionally rejecting here.
            DataType nativeDtype = nativeOutputDataType(Collections.singletonList(x.dataType()));
            Preconditions.checkArgument(nativeDtype != null && nativeDtype.isFPType(),
                    "Op.X must be one of floating types: x.datatype=%s for op %s", x.dataType(), getClass());
            if (z != null)
                Preconditions.checkArgument(z.dataType() == nativeDtype,
                        "Op.Z must match the native-promoted output type: expected=%s, z.datatype=%s for op %s",
                        nativeDtype, z.dataType(), getClass());
            return true;
        }

        if (y != null) {
            Preconditions.checkArgument(y.isR(), "Op.Y must be one of floating types: y.datatype=%s for op %s", y.dataType(), getClass());

            if (!experimentalMode)
                Preconditions.checkArgument(x.dataType() == y.dataType(), "Op.X must have same data type as Op.Y");
        }

        if (z() != null)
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
        if (x.isEmpty()) {
            return Collections.singletonList(Nd4j.createBuffer(
                    LongShapeDescriptor.emptyWithShape(x.shape(), x.dataType()).toShapeInfo()));
        }
        return Collections.singletonList(Nd4j.createBuffer(LongShapeDescriptor.fromShape(x.shape(), x.dataType()).toShapeInfo()));
    }

    @Override
    public List<DataBuffer> calculateOutputShape(OpContext oc) {
        List<DataBuffer> cached = getCachedOutputShapes(oc);
        if (cached != null) return cached;

        INDArray in0 = oc.getInputArray(0);
        if(in0 == null)
            return Collections.emptyList();
        // Defer to native's own shape/dtype decision (see BaseOp#nativeOutputShape) whenever it
        // can answer; only a non-FP-input or value-dependent rejection falls through to the
        // Java-side rule below, which must keep agreeing with native's same-mode behavior.
        List<DataBuffer> ret = nativeOutputShape(in0);
        if (ret == null) {
            if (in0.isEmpty()) {
                // Preserve shape AND EMPTY bit (fromShape omits the EMPTY bit)
                ret = Collections.singletonList(Nd4j.createBuffer(
                        LongShapeDescriptor.emptyWithShape(in0.shape(), in0.dataType()).toShapeInfo()));
            } else {
                ret = Collections.singletonList(Nd4j.createBuffer(
                        LongShapeDescriptor.fromShape(in0.shape(), in0.dataType()).toShapeInfo()));
            }
        }
        setCachedOutputShapes(oc, ret);
        return ret;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 1, "Expected exactly 1 input datatype for %s, got input %s", getClass(), dataTypes);
        // Defer to native's own dtype decision (see BaseOp#nativeOutputDataType) whenever it can
        // answer: some "strict" ops (e.g. log1p, which declares setAllowedInputTypes(ANY)) widen
        // a non-FP input to float natively, so the FP-only rule below must not run first.
        DataType nativeDtype = nativeOutputDataType(dataTypes);
        if (nativeDtype != null)
            return Collections.singletonList(nativeDtype);
        //All other strict transform ops: FP in, FP out
        Preconditions.checkState(dataTypes.get(0).isFPType(), "Only floating point types are supported for strict tranform ops - got %s", dataTypes.get(0));
        return dataTypes;
    }
}
