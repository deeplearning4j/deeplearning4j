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

package org.nd4j.linalg.api.ops.impl.broadcast;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseBroadcastOp;

import java.util.List;

/**
 * Any legacy broadcast kernel, addressed by its native {@code BROADCAST_OPS} number
 * ({@code libnd4j/include/loops/legacy_ops.h}), the way native's {@code LegacyBroadcastOp} wrapper
 * addresses it. Kernels with no dedicated broadcast class (Pow 7, ReverseMod 20, SafeDivide 21, Mod 22,
 * DivideNoNan 31, IGamma 32, Xlogy 36, ...) are reachable through it, and so is a kernel whose table entry
 * names a class of another family. It has no gradient: the kernel's derivative is not known by number.
 */
public class NativeBroadcastOp extends BaseBroadcastOp {
    private int nativeOpNum = -1;

    public NativeBroadcastOp() {}

    public NativeBroadcastOp(INDArray x, INDArray y, INDArray z, int nativeOpNum, long... dimension) {
        super(x, y, z, dimension);
        this.nativeOpNum = nativeOpNum;
    }

    public NativeBroadcastOp(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, long[] dimension, int nativeOpNum) {
        super(sameDiff, i_v1, i_v2, dimension);
        this.nativeOpNum = nativeOpNum;
    }

    /** Sets the native number on an instance created without one (graph deserialization). */
    public void setNativeOpNum(int nativeOpNum) {
        this.nativeOpNum = nativeOpNum;
    }

    @Override
    public int opNum() {
        if (nativeOpNum < 0) {
            throw new IllegalStateException("NativeBroadcastOp was constructed without a native BROADCAST_OPS number");
        }
        return nativeOpNum;
    }

    @Override
    public String opName() {
        return "native_broadcast";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No ONNX op name found for: " + getClass().getName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        throw new UnsupportedOperationException("NativeBroadcastOp (native BROADCAST_OPS " + nativeOpNum
                + ") has no gradient: use the op's dedicated class to differentiate it");
    }
}
