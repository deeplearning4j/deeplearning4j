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
 * SSD / tiered-cache streaming routed Mixture-of-Experts FFN ({@code moe_stream_ffn}).
 *
 * <p>Streams routed experts on demand from a native {@code ExpertStreamStore} (3-tier discrete GPU:
 * VRAM &larr; pinned Host RAM &larr; NVMe {@code io_uring}/{@code O_DIRECT}, or 2-tier unified/CPU:
 * RAM &larr; NVMe) with hit/miss compute/I/O overlap, automatic wave splitting for wide prefill, and
 * optional decode-only bounded Cache-Aware Routing (CAR) when {@code routerProbs} is supplied.</p>
 */
public class MoeStreamFfn extends DynamicCustomOp {

    public static final int ACT_CLAMPED_SQUARED_RELU = MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU;
    public static final int ACT_SQUARED_RELU = MoeIndexedFfn.ACT_SQUARED_RELU;
    public static final int ACT_SILU = MoeIndexedFfn.ACT_SILU;
    public static final int ACT_SWIGLU = MoeIndexedFfn.ACT_SWIGLU;

    public MoeStreamFfn() {
    }

    /** SameDiff graph constructor without CAR router probabilities (strict exact routing). */
    public MoeStreamFfn(SameDiff sd, SDVariable x, SDVariable topkIdx, SDVariable topkWeights,
                        long storeId, int layerIdx, int actKind, float clampScale,
                        boolean floatOutput, boolean allowCar) {
        super(null, sd, new SDVariable[]{x, topkIdx, topkWeights});
        addIArgument(storeId, layerIdx, actKind, floatOutput ? 1 : 0, allowCar ? 1 : 0);
        addTArgument(clampScale);
    }

    /** SameDiff graph constructor with optional {@code routerProbs} for decode-only bounded CAR. */
    public MoeStreamFfn(SameDiff sd, SDVariable x, SDVariable topkIdx, SDVariable topkWeights,
                        SDVariable routerProbs,
                        long storeId, int layerIdx, int actKind, float clampScale,
                        boolean floatOutput, boolean allowCar) {
        super(null, sd, routerProbs != null
                ? new SDVariable[]{x, topkIdx, topkWeights, routerProbs}
                : new SDVariable[]{x, topkIdx, topkWeights});
        addIArgument(storeId, layerIdx, actKind, floatOutput ? 1 : 0, allowCar ? 1 : 0);
        addTArgument(clampScale);
    }

    /** Eager ND4J constructor without CAR router probabilities. */
    public MoeStreamFfn(INDArray x, INDArray topkIdx, INDArray topkWeights,
                        long storeId, int layerIdx, int actKind, float clampScale,
                        boolean floatOutput, boolean allowCar) {
        this(x, topkIdx, topkWeights, null, storeId, layerIdx, actKind, clampScale, floatOutput, allowCar);
    }

    /** Eager ND4J constructor with optional {@code routerProbs} for decode-only bounded CAR. */
    public MoeStreamFfn(INDArray x, INDArray topkIdx, INDArray topkWeights,
                        INDArray routerProbs,
                        long storeId, int layerIdx, int actKind, float clampScale,
                        boolean floatOutput, boolean allowCar) {
        super(null, routerProbs != null
                ? new INDArray[]{x, topkIdx, topkWeights, routerProbs}
                : new INDArray[]{x, topkIdx, topkWeights}, null);
        addIArgument(storeId, layerIdx, actKind, floatOutput ? 1 : 0, allowCar ? 1 : 0);
        addTArgument(clampScale);
    }

    @Override
    public String opName() {
        return "moe_stream_ffn";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null
                        && (inputDataTypes.size() == 3 || inputDataTypes.size() == 4),
                "MoeStreamFfn requires 3 (x, topkIdx, topkWeights) or 4 (+ routerProbs) inputs");
        DataType xType = inputDataTypes.get(0);
        Preconditions.checkArgument(xType.isFPType(),
                "MoeStreamFfn input x must be floating point, got %s", xType);
        boolean floatOut = iArguments.size() > 3 && iArguments.get(3) == 1;
        return Collections.singletonList(floatOut ? DataType.FLOAT : xType);
    }
}
