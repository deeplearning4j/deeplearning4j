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

package org.nd4j.linalg.api.ops.impl.scalar;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseScalarOp;

import java.util.List;

/**
 * Any legacy scalar kernel, addressed by its native {@code SCALAR_OPS} number
 * ({@code libnd4j/include/loops/legacy_ops.h}), the way native's {@code LegacyScalarOp} wrapper
 * addresses it. Kernels with no dedicated Java class (ELU 7, Mod 15, FloorDiv 20, SquaredSubtract 22,
 * Xlogy 51, ...) are reachable through it, and so is a kernel whose dedicated class carries a
 * different number. It has no gradient: the kernel's derivative is not known by number.
 */
public class NativeScalarOp extends BaseScalarOp {
    private int nativeOpNum = -1;

    public NativeScalarOp() {}

    public NativeScalarOp(INDArray x, Number num, int nativeOpNum) {
        super(x, num);
        this.nativeOpNum = nativeOpNum;
    }

    public NativeScalarOp(INDArray x, INDArray z, Number num, int nativeOpNum) {
        super(x, z, num);
        this.nativeOpNum = nativeOpNum;
    }

    public NativeScalarOp(SameDiff sd, SDVariable in, Number number, int nativeOpNum) {
        super(sd, in, number);
        this.nativeOpNum = nativeOpNum;
    }

    /** The kernel with its extraParams ({@code extraArgs}, null for none): CompareAndSet's compare, eps and mode. */
    public NativeScalarOp(SameDiff sd, SDVariable in, Number number, Object[] extraArgs, int nativeOpNum) {
        super(sd, in, number, extraArgs);
        this.nativeOpNum = nativeOpNum;
    }

    /** Sets the native number on an instance created without one (graph deserialization). */
    public void setNativeOpNum(int nativeOpNum) {
        this.nativeOpNum = nativeOpNum;
    }

    @Override
    public int opNum() {
        if (nativeOpNum < 0) {
            throw new IllegalStateException("NativeScalarOp was constructed without a native SCALAR_OPS number");
        }
        return nativeOpNum;
    }

    @Override
    public String opName() {
        return "native_scalar";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v1) {
        throw new UnsupportedOperationException("NativeScalarOp (native SCALAR_OPS " + nativeOpNum
                + ") has no gradient: use the op's dedicated class to differentiate it");
    }
}
