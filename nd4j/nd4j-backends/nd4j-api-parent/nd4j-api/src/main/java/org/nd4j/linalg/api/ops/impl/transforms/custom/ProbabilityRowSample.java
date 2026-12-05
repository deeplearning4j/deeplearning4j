/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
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

import lombok.Getter;
import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

/**
 * One token per probability row by the index-order inverse CDF (ADR-0188).
 *
 * Draws one token per row of caller-supplied probability rows (the rows {@link
 * TokenSampleProbabilities} or a stochastic drafter stores): the first index, in vocabulary
 * order, whose running mass of strictly positive weights reaches {@code u * totalMass} — the
 * draw {@link TokenSample} makes. A row without positive weight draws 0. The uniforms are the
 * decode sampler's own Philox stream, drawn inside the op from the root seed operand:
 * {@code uniforms[i] = tokenSampleUniform(rootSeed, firstRow + i, the sampler's draw target)}.
 * Row 0 is the scalar sampler's own, rows {@code [1, K+1]} the verification's, rows
 * {@code [64, 64+K)} the drafts'.
 *
 * Inputs:
 *   0: probabilities — C-ordered floating weights, {@code rows * vocab} elements of any rank
 *      (non-negative; a zero weight is never drawn)
 *
 * Output:
 *   0: tokens INT64 {@code [rows]} (0 when a row has no positive weight)
 *
 * Int args:
 *   0: rootSeed (the resolved step root, &gt; 0)
 *   1: firstRow (the stream row of element 0)
 */
@NoArgsConstructor
public class ProbabilityRowSample extends DynamicCustomOp {

    /** Int args the op takes: rootSeed, firstRow. */
    public static final int BASE_IARGS = 2;

    @Getter private long rootSeed = 0;
    @Getter private long firstRow = 0;

    public ProbabilityRowSample(INDArray probabilities, long rootSeed, long firstRow) {
        super(new INDArray[]{probabilities}, null);
        this.rootSeed = rootSeed;
        this.firstRow = firstRow;
        addIArgument(rootSeed, firstRow);
    }

    public ProbabilityRowSample(SameDiff sameDiff, SDVariable probabilities, long rootSeed, long firstRow) {
        super(null, sameDiff, new SDVariable[]{probabilities}, false);
        this.rootSeed = rootSeed;
        this.firstRow = firstRow;
        addIArgument(rootSeed, firstRow);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (iArguments.size() > 0) this.rootSeed = iArguments.get(0);
        if (iArguments.size() > 1) this.firstRow = iArguments.get(1);
    }

    @Override
    public String opName() {
        return "probability_row_sample";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Collections.singletonList(DataType.INT64);
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }
}
