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

package org.nd4j.linalg.api.ops.impl.reduce.custom;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.VarianceBp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Variance reduction along dimensions. Matches the native {@code reduce_variance} CUSTOM_OP_IMPL
 * (libnd4j/include/ops/declarable/generic/reduce/reduceVariance.cpp): a variable-input reduce
 * (dimensions supplied either as iArgs or as an axes tensor input), with {@code bArgs[0]=keepDims},
 * {@code bArgs[1]=biasCorrected}.
 *
 * <p>This has no legacy {@code REDUCE_FLOAT_OPS} enum slot (unlike {@code reduce_sum}/{@code
 * reduce_mean}/{@code reduce_sqnorm}/{@code reduce_norm_max}, which alias a legacy same-type
 * reduction and so extend {@code BaseReduceFloatOp}): {@code var}/{@code std} already occupy the
 * legacy SummaryStatsOps path under a different declarable name ({@link
 * org.nd4j.linalg.api.ops.impl.summarystats.Variance}). This class therefore extends {@link
 * DynamicCustomOp} directly, following the same no-legacy-opNum pattern as {@link
 * org.nd4j.linalg.api.ops.impl.reduce.custom.LogSumExp}, instead of inheriting an arbitrary/wrong
 * legacy opNum from {@code BaseReduceFloatOp}.
 *
 * <p>Output dtype follows the native shape function's {@code DataTypeUtils::pickFloatingType}
 * rule: a floating-point input keeps its own type; any other input type promotes to {@link
 * Nd4j#defaultFloatingPointType()}.
 */
public class ReduceVariance extends DynamicCustomOp {

    private boolean keepDims;
    private boolean biasCorrected;

    public ReduceVariance() {
    }

    public ReduceVariance(SameDiff sameDiff, SDVariable x, boolean keepDims, boolean biasCorrected, long... dimensions) {
        super(null, sameDiff, new SDVariable[]{x}, false);
        this.keepDims = keepDims;
        this.biasCorrected = biasCorrected;
        if (dimensions != null && dimensions.length > 0) {
            addIArgument(dimensions);
        }
        addBArgument(keepDims, biasCorrected);
    }

    public ReduceVariance(SameDiff sameDiff, SDVariable x, long... dimensions) {
        this(sameDiff, x, false, false, dimensions);
    }

    public ReduceVariance(INDArray x, INDArray output, boolean keepDims, boolean biasCorrected, long... dimensions) {
        super(new INDArray[]{x}, output != null ? new INDArray[]{output} : null);
        this.keepDims = keepDims;
        this.biasCorrected = biasCorrected;
        if (dimensions != null && dimensions.length > 0) {
            addIArgument(dimensions);
        }
        addBArgument(keepDims, biasCorrected);
    }

    public ReduceVariance(INDArray x, boolean keepDims, boolean biasCorrected, long... dimensions) {
        this(x, null, keepDims, biasCorrected, dimensions);
    }

    @Override
    public String opName() {
        return "reduce_variance";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && (dataTypes.size() == 1 || dataTypes.size() == 2),
                "Expected 1 or 2 input datatypes for %s, got %s", getClass(), dataTypes);
        if (dataTypes.get(0).isFPType()) {
            return Collections.singletonList(dataTypes.get(0));
        }
        return Collections.singletonList(Nd4j.defaultFloatingPointType());
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (bArguments.size() > 0) {
            this.keepDims = bArguments.get(0);
        }
        if (bArguments.size() > 1) {
            this.biasCorrected = bArguments.get(1);
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        if (args().length > 1) {
            SDVariable gradX = new VarianceBp(sameDiff, arg(0), gradients.get(0), keepDims, arg(1), biasCorrected).outputVariable();
            return Arrays.asList(gradX, sameDiff.zerosLike(arg(1)));
        }
        return new VarianceBp(sameDiff, arg(0), gradients.get(0), biasCorrected, keepDims, iArgs()).outputs();
    }
}
