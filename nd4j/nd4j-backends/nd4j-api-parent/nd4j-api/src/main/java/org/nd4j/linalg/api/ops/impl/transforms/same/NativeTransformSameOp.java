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

package org.nd4j.linalg.api.ops.impl.transforms.same;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformSameOp;

import java.util.List;

/**
 * Any legacy one-input transform kernel of the same-type family, addressed by its native {@code TRANSFORM_SAME_OPS}
 * number ({@code libnd4j/include/loops/legacy_ops.h}), the way native's {@code LegacyTransformSameOp} wrapper
 * addresses it: {@code z} in x's type, the kernel's extraParams taken from {@code extraArgs}. Kernels with no Java
 * class running them by that number (ClipByValue 19, whose extraParams are its min and max) are reachable through it.
 * It has no gradient: the kernel's derivative is not known by number.
 */
public class NativeTransformSameOp extends BaseTransformSameOp {
    private int nativeOpNum = -1;

    public NativeTransformSameOp() {}

    public NativeTransformSameOp(SameDiff sameDiff, SDVariable x, Object[] extraArgs, int nativeOpNum) {
        super(sameDiff, x, extraArgs);
        this.nativeOpNum = nativeOpNum;
    }

    public NativeTransformSameOp(INDArray x, INDArray z, Object[] extraArgs, int nativeOpNum) {
        super(x, z);
        this.extraArgs = extraArgs;
        this.nativeOpNum = nativeOpNum;
    }

    /** Sets the native number on an instance created without one (graph deserialization). */
    public void setNativeOpNum(int nativeOpNum) {
        this.nativeOpNum = nativeOpNum;
    }

    @Override
    public int opNum() {
        if (nativeOpNum < 0) {
            throw new IllegalStateException(
                    "NativeTransformSameOp was constructed without a native TRANSFORM_SAME_OPS number");
        }
        return nativeOpNum;
    }

    @Override
    public String opName() {
        return "native_transform_same";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        throw new UnsupportedOperationException("NativeTransformSameOp (native TRANSFORM_SAME_OPS " + nativeOpNum
                + ") has no gradient: use the op's dedicated class to differentiate it");
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " + opName());
    }
}
