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

package org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformSameOp;

import java.util.Arrays;
import java.util.List;

public class Axpy extends BaseTransformSameOp {

    private double p;

    /**
     * The native kernel reads alpha from {@code params[0]} (libnd4j/include/ops/ops.h,
     * {@code DECLARE_BINARY_COPY_OP(Axpy, ...)}: {@code params[0] * d1 + d2}) and nothing from
     * {@code params[1]}. The executor hands the kernel {@code extraArgs} only (NativeOpExecutioner
     * {@code getPointerForExtraArgs}: a null {@code extraArgs} is a null {@code params}), so every
     * constructor, SameDiff ones included, has to put alpha in {@code extraArgs}. The SameDiff graph has no
     * element count at construction time, and the kernel never reads {@code n}, so those constructors pass 0.
     */
    private void setAlpha(double p, double n) {
        this.p = p;
        this.extraArgs = new Object[] {p, n};
    }

    /** Alpha as the kernel sees it; falls back to the field for an instance whose extraArgs were never set. */
    private double alpha() {
        if (extraArgs != null && extraArgs.length > 0 && extraArgs[0] instanceof Number) {
            return ((Number) extraArgs[0]).doubleValue();
        }
        return p;
    }

    public Axpy(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, double p) {
        super(sameDiff, i_v1, i_v2);
        setAlpha(p, 0.0);
    }

    public Axpy(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, boolean inPlace, double p) {
        super(sameDiff, i_v1, i_v2, inPlace);
        setAlpha(p, 0.0);
    }

    public Axpy(SameDiff sameDiff, double p) {
        super(sameDiff);
        setAlpha(p, 0.0);
    }

    public Axpy(SameDiff sameDiff, SDVariable i_v, boolean inPlace, double p) {
        super(sameDiff, i_v, inPlace);
        setAlpha(p, 0.0);
    }

    public Axpy() {

    }

    public Axpy(INDArray x, INDArray y, INDArray z, double p) {
        this(x,y,z,p,x.length());
    }

    public Axpy(INDArray x, INDArray y, INDArray z, double p, long n) {
        super(x,y,z);
        setAlpha(p, (double) n);
    }

    @Override
    public int opNum() {
        return 10;
    }

    @Override
    public String opName() {
        return "axpy";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }


    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // axpy(x,y) = p*x + y (libnd4j/include/ops/ops.h DECLARE_BINARY_COPY_OP(Axpy, ..., params[0]*d1+d2, ...),
        // legacy pairwise transform op 10). Linear in both operands: d/dx = p, d/dy = 1.
        SDVariable grad = f1.get(0);
        SDVariable dx = grad.mul(alpha());
        SDVariable dy = grad;
        return Arrays.asList(dx, dy);
    }
}
