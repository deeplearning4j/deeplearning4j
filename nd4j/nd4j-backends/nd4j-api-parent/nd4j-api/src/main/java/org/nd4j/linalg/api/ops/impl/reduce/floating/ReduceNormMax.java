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
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseReduceFloatOp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.NormMaxBp;

import java.util.List;

/**
 * Max-norm ({@code max(abs(x))}) reduction along dimensions, matching the native {@code
 * reduce_norm_max} CUSTOM_OP_IMPL (libnd4j/include/ops/declarable/generic/reduce/reduce_norm_max.cpp),
 * which computes via {@code input->reduceAlongDimension(reduce::NormMax, ...)} -- the same legacy
 * {@code REDUCE_FLOAT_OPS} kernel (opNum 4) that {@link NormMax} wraps, and which
 * {@code KernelSpecOpTable.cpp}'s {@code legacyAlias(graph::LEGACY_REDUCE_FLOAT, reduce::NormMax,
 * "reduce_norm_max")} registers as a declarable-op alias of.
 *
 * <p>This is a separate class from {@link NormMax} rather than a fix to it: {@link
 * NormMax#opName()} returns {@code "reduce_normmax"} (no underscore before "max"), a declarable
 * op name with no CUSTOM_OP_IMPL registration in the current native tree -- changing it is out of
 * scope for this facade addition and risks an uncoordinated behavior change to {@link NormMax}'s
 * existing callers. {@code ReduceNormMax} exposes the real, currently-registered
 * {@code "reduce_norm_max"} op under its own name, reusing {@link NormMax}'s opNum (4) because it
 * is the same legacy reduction, and delegates {@code doDiff} to the existing {@link NormMaxBp}
 * (opName {@code "reduce_norm_max_bp"}), which already matches this op name exactly.
 */
public class ReduceNormMax extends BaseReduceFloatOp {
    public ReduceNormMax(SameDiff sameDiff, SDVariable input, boolean keepDims, long... dimensions) {
        super(sameDiff, input, keepDims, dimensions);
    }

    public ReduceNormMax(SameDiff sameDiff, SDVariable i_v, SDVariable i_v2, long[] dimensions) {
        super(sameDiff, i_v, i_v2, dimensions);
    }

    public ReduceNormMax(SameDiff sameDiff, SDVariable input, long[] dimensions, boolean keepDims) {
        super(sameDiff, input, dimensions, keepDims);
    }

    public ReduceNormMax(SameDiff sameDiff, SDVariable input, long... dimensions) {
        super(sameDiff, input, dimensions);
    }

    public ReduceNormMax(INDArray input, INDArray output, boolean keepDims, long... dimensions) {
        super(input, output, keepDims, dimensions);
    }

    public ReduceNormMax(INDArray x, INDArray y, INDArray z, long... dimensions) {
        super(x, y, z, dimensions);
    }

    public ReduceNormMax(INDArray x, INDArray z, long... dimensions) {
        super(x, z, dimensions);
    }

    public ReduceNormMax(INDArray input, boolean keepDims, long... dimensions) {
        this(input, null, keepDims, dimensions);
    }

    public ReduceNormMax() {
    }

    public ReduceNormMax(INDArray x, long... dimensions) {
        super(x, dimensions);
    }

    @Override
    public int opNum() {
        return 4;
    }

    @Override
    public String opName() {
        return "reduce_norm_max";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No Onnx op found for" + getClass().getName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No Tensorflow op found for" + getClass().getName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable gradX = hasDynamicDimensions()
                ? new NormMaxBp(sameDiff, arg(), grad.get(0), keepDims, dynamicDimensionsArg()).outputVariable()
                : new NormMaxBp(sameDiff, arg(), grad.get(0), keepDims, dimensions).outputVariable();
        return wrapDiffResult(gradX);
    }
}
