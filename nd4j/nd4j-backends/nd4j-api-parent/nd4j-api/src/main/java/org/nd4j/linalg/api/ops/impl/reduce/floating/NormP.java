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

package org.nd4j.linalg.api.ops.impl.reduce.floating;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseReduceFloatOp;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Collections;
import java.util.List;

/**
 * p-norm over the reduced elements: {@code (sum(|x|^p))^(1/p)}, native legacy REDUCE_FLOAT opNum 6
 * ({@code NormP}, libnd4j/include/ops/ops.h). The exponent {@code p} is the single extra argument
 * the kernel reads as {@code extraParams[0]} (both in {@code op} and in {@code postProcess}), so it
 * is carried in {@link #extraArgs} - it is also what FlatBuffers serialization round-trips. A
 * missing extra-args buffer is a null dereference natively, which is why every constructor that
 * builds an executable op takes {@code p}.
 *
 * <p>Accepts every floating and integer input type, like its siblings; the result is always
 * floating point.
 *
 * <p>There is no native backward declarable for this reduction, so {@link #doDiff} expresses the
 * gradient as a SameDiff composition: {@code dL/dx = g * sign(x) * (|x| / ||x||_p)^(p-1)}.
 */
public class NormP extends BaseReduceFloatOp {
    public NormP(SameDiff sameDiff, SDVariable i_v, double p, boolean keepDims, long[] dimensions) {
        super(sameDiff, i_v, dimensions, keepDims);
        setP(p);
    }

    public NormP(SameDiff sameDiff, SDVariable input, double p, long[] dimensions, boolean keepDims) {
        super(sameDiff, input, dimensions, keepDims);
        setP(p);
    }

    public NormP(SameDiff sameDiff, SDVariable input, double p, long... dimensions) {
        super(sameDiff, input, dimensions);
        setP(p);
    }

    public NormP(SameDiff sameDiff, SDVariable i_v, double p, boolean keepDims, SDVariable dimensions) {
        super(sameDiff, i_v, keepDims, dimensions);
        setP(p);
    }

    public NormP(SameDiff sameDiff, SDVariable input, SDVariable dimensions, double p, boolean keepDims) {
        super(sameDiff, input, dimensions, keepDims);
        setP(p);
    }

    public NormP(SameDiff sameDiff, SDVariable input, SDVariable dimensions, double p) {
        super(sameDiff, input, dimensions);
        setP(p);
    }

    public NormP(INDArray input, INDArray output, double p, boolean keepDims, long... dimensions) {
        super(input, output, keepDims, dimensions);
        setP(p);
    }

    public NormP(INDArray x, double p, long... dimensions) {
        super(x, dimensions);
        setP(p);
    }

    public NormP(INDArray x, double p, boolean keepDims, long... dimensions) {
        super(x, keepDims, dimensions);
        setP(p);
    }

    public NormP(INDArray x, INDArray z, double p, long... dimensions) {
        super(x, null, z, dimensions);
        setP(p);
    }

    public NormP(INDArray x, INDArray y, INDArray z, double p, boolean keepDims, long... dimensions) {
        super(x, y, z, keepDims, dimensions);
        setP(p);
    }

    /** Deserialization / class-registry constructor: {@code p} arrives later via {@link #setExtraArgs}. */
    public NormP() {
    }

    private void setP(double p) {
        this.extraArgs = new Object[]{p};
    }

    /** The exponent {@code p}, read from the extra arguments the native kernel consumes. */
    public double getP() {
        Preconditions.checkState(extraArgs != null && extraArgs.length >= 1 && extraArgs[0] instanceof Number,
                "NormP has no exponent p set in its extra arguments");
        return ((Number) extraArgs[0]).doubleValue();
    }

    @Override
    public INDArray noOp() {
        return Transforms.abs(x());
    }

    @Override
    public int opNum() {
        return 6;
    }

    @Override
    public String opName() {
        return "reduce_normp";
    }

    /**
     * y = (sum |x|^p)^(1/p) =&gt; dy/dx_i = sign(x_i) * |x_i|^(p-1) * y^(1-p) = sign(x_i) * (|x_i|/y)^(p-1).
     * The upstream gradient is reshaped to the keepDims=true shape of the norm so it broadcasts
     * against {@code x} regardless of which axes were reduced (a no-op when keepDims is already true).
     * The reduction axes may be static ({@link #dimensions}) or a runtime integer tensor (arg 1).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        double p = getP();
        SDVariable x = arg();
        SDVariable absX = sameDiff.math().abs(x);
        SDVariable sumPowP = sumKeepingDims(absX.pow(p));
        SDVariable norm = sumPowP.pow(1.0 / p);
        SDVariable gradAtOutput = keepDims ? grad.get(0) : grad.get(0).reshape(norm.shape());
        SDVariable dLdx = gradAtOutput.mul(sameDiff.math().sign(x)).mul(absX.div(norm).pow(p - 1.0));
        return Collections.singletonList(dLdx);
    }

    /** sum(in, axes, keepDims=true) for either static long[] dimensions or a runtime axes tensor. */
    private SDVariable sumKeepingDims(SDVariable in) {
        SDVariable[] args = args();
        if (args.length == 2 && args[1].dataType().isIntType()) {
            return sameDiff.math().sum(in, args[1], true);
        }
        return in.sum(true, dimensions == null ? new long[0] : dimensions);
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
