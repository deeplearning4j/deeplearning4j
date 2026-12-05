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

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Sampled speculative verification of one drafted window (ADR-0188).
 *
 * Verifies K drafted tokens d_0..d_{K-1} against the target distributions p_0..p_K of the
 * window's K+1 rows (row r judges d_r, row K is the bonus row): accept d_r iff
 * {@code u_r < min(1, p_r(d_r) / q_r(d_r))}; the first rejection ends the window; the emitted
 * token is the index-order draw over the normalized residual {@code max(0, p_a - q_a)} of the
 * rejected row a, or over p_K when every draft was accepted. The committed sequence is
 * distributed exactly as K+1 non-speculative samples from p, for any drafter (Leviathan/Chen
 * 2023). The uniforms are the decode sampler's Philox stream at rows {@code base + r} (the
 * accept tests) and {@code base + K} (the single residual / bonus draw), drawn inside the op
 * from the root seed operand.
 *
 * Inputs:
 *   0: targetProbs   [1, K+1, vocab] FLOAT — the processed target distributions
 *   1: draftProbs    [1, K, vocab] FLOAT of the same dtype — the draft distributions; ABSENT
 *      (two-input form) when the drafts are deterministic proposals (q = point mass at d_r)
 *   2: draftTokenIds [K] of any integer type (INT8..INT64, UINT8..UINT64; a UINT64 id &gt;= 2^63 lies beyond every
 *      vocab, so its draft is rejected) — the drafts; the first negative id ends the proposal early
 *
 * Outputs:
 *   0: tokens INT64 [1, K+1]: accepted drafts at [0, accepted), the residual / bonus token at
 *      index accepted, -1 after that
 *   1: accepted INT64 [1]: the number of accepted DRAFT tokens
 *
 * Int args:
 *   0: rootSeed (the resolved step root, &gt; 0)
 *   1: rowBase  (default 1 = the verification row base; row 0 is the scalar sampler's own)
 */
@NoArgsConstructor
public class SpeculativeVerify extends DynamicCustomOp {

    /** Int args the op takes: rootSeed, rowBase. */
    public static final int BASE_IARGS = 2;

    /** The default verification row base (speculative_decoding.h kSpeculativeVerifyRowBase). */
    public static final long DEFAULT_ROW_BASE = 1;

    @Getter private long rootSeed = 0;
    @Getter private long rowBase = DEFAULT_ROW_BASE;

    /** Deterministic drafts (point masses): no draft distributions. */
    public SpeculativeVerify(INDArray targetProbs, INDArray draftTokenIds, long rootSeed, long rowBase) {
        super(new INDArray[]{targetProbs, draftTokenIds}, null);
        this.rootSeed = rootSeed;
        this.rowBase = rowBase;
        addIArgument(rootSeed, rowBase);
    }

    /**
     * Stochastic drafts: the draft distributions ride input 1, the ids input 2. A null {@code draftProbs} is the
     * two-input deterministic form (the generated namespace passes null for the absent optional input).
     */
    public SpeculativeVerify(INDArray targetProbs, INDArray draftProbs, INDArray draftTokenIds, long rootSeed,
                             long rowBase) {
        super(draftProbs == null ? new INDArray[]{targetProbs, draftTokenIds}
                : new INDArray[]{targetProbs, draftProbs, draftTokenIds}, null);
        this.rootSeed = rootSeed;
        this.rowBase = rowBase;
        addIArgument(rootSeed, rowBase);
    }

    public SpeculativeVerify(SameDiff sameDiff, SDVariable targetProbs, SDVariable draftTokenIds, long rootSeed,
                             long rowBase) {
        super(null, sameDiff, new SDVariable[]{targetProbs, draftTokenIds}, false);
        this.rootSeed = rootSeed;
        this.rowBase = rowBase;
        addIArgument(rootSeed, rowBase);
    }

    public SpeculativeVerify(SameDiff sameDiff, SDVariable targetProbs, SDVariable draftProbs, SDVariable draftTokenIds,
                             long rootSeed, long rowBase) {
        // A null draftProbs is the two-input deterministic form (the generated SDNN passes null when it is absent).
        super(null, sameDiff, draftProbs == null ? new SDVariable[]{targetProbs, draftTokenIds}
                : new SDVariable[]{targetProbs, draftProbs, draftTokenIds}, false);
        this.rootSeed = rootSeed;
        this.rowBase = rowBase;
        addIArgument(rootSeed, rowBase);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (iArguments.size() > 0) this.rootSeed = iArguments.get(0);
        if (iArguments.size() > 1) this.rowBase = iArguments.get(1);
    }

    @Override
    public String opName() {
        return "speculative_verify";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Arrays.asList(DataType.INT64, DataType.INT64);
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }
}
