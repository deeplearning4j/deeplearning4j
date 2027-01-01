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

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

/**
 * CASPEeR two-stage calibrated 2-bit LM-head pre-screening + exact sparse rescoring
 * ({@code casper_lm_head}).
 *
 * <p>Screens all {@code V} vocabulary rows using a Lloyd-Max 2-bit copy with per-row shrinkage
 * rescue, retains up to {@code capacity} candidates per activation row, and rescores only those
 * candidates against {@code exactWeights} (dense {@code [V, K]} when {@code exactQuantType == -1},
 * or GGML-packed 1D {@code INT8} when {@code exactQuantType >= 0}). Transparently falls back to
 * full exact projection on overflow or when {@code M > maxScreenRows}.</p>
 */
public class CasperLmHead extends DynamicCustomOp {

    public static final int EXACT_DENSE = -1;
    public static final int DEFAULT_GROUP_SIZE = 64;
    public static final int DEFAULT_CAPACITY = 2048;
    public static final int DEFAULT_MAX_SCREEN_ROWS = 32;

    public CasperLmHead() {
    }

    public CasperLmHead(SameDiff sd,
                        SDVariable activations,
                        SDVariable exactWeights,
                        SDVariable packed2Bit,
                        SDVariable groupMeta,
                        SDVariable rowBounds,
                        int exactQuantType,
                        long vocabSize,
                        long hiddenDim,
                        int groupSize,
                        int capacity,
                        DataType outputDtype,
                        int maxScreenRows,
                        double margin) {
        super(null, sd, rowBounds != null
                ? new SDVariable[]{activations, exactWeights, packed2Bit, groupMeta, rowBounds}
                : new SDVariable[]{activations, exactWeights, packed2Bit, groupMeta});
        addIArgument(exactQuantType, vocabSize, hiddenDim, groupSize, capacity,
                outputDtype != null ? GGMLDequantize.outputCode(outputDtype) : -1,
                maxScreenRows);
        addTArgument(margin);
    }

    public CasperLmHead(INDArray activations,
                        INDArray exactWeights,
                        INDArray packed2Bit,
                        INDArray groupMeta,
                        INDArray rowBounds,
                        int exactQuantType,
                        long vocabSize,
                        long hiddenDim,
                        int groupSize,
                        int capacity,
                        DataType outputDtype,
                        int maxScreenRows,
                        double margin) {
        super(null, rowBounds != null
                ? new INDArray[]{activations, exactWeights, packed2Bit, groupMeta, rowBounds}
                : new INDArray[]{activations, exactWeights, packed2Bit, groupMeta}, null);
        addIArgument(exactQuantType, vocabSize, hiddenDim, groupSize, capacity,
                outputDtype != null ? GGMLDequantize.outputCode(outputDtype) : -1,
                maxScreenRows);
        addTArgument(margin);
    }

    @Override
    public String opName() {
        return "casper_lm_head";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && inputDataTypes.size() >= 4 && inputDataTypes.size() <= 5,
                "CasperLmHead requires 4 or 5 inputs (activations, exactWeights, packed2Bit, groupMeta[, rowBounds])");
        if (iArguments != null && iArguments.size() >= 6 && iArguments.get(5) >= 0) {
            return Collections.singletonList(outputCodeToDataType(iArguments.get(5).intValue()));
        }
        return Collections.singletonList(inputDataTypes.get(0));
    }

    private static DataType outputCodeToDataType(int code) {
        switch (code) {
            case 0:
                return DataType.FLOAT;
            case 1:
                return DataType.HALF;
            case 2:
                return DataType.BFLOAT16;
            case 3:
                return DataType.DOUBLE;
            default:
                throw new IllegalArgumentException("Unsupported CasperLmHead outputDtype code: " + code);
        }
    }
}
