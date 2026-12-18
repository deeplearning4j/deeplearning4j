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
 * Fused GEMM + SwiGLU activation.
 * <p>
 * Computes the gated linear unit with SiLU (Swish) activation in a single
 * fused kernel, commonly used in LLM feed-forward blocks:
 * <pre>
 *   output = silu(input @ wGate) * (input @ wUp)
 * </pre>
 * Optionally fuses a preceding residual add + RMSNorm when {@code skip} and {@code gamma}
 * are provided as inputs 3 and 4 (with {@code tArg[0] = epsilon} and {@code bArg[0] = emitHiddenOut}):
 * <pre>
 *   hidden = input + skip
 *   normed = rmsNorm(hidden, gamma, epsilon)
 *   output = silu(normed @ wGate) * (normed @ wUp)
 * </pre>
 *
 * Adam Gibson
 */
@NoArgsConstructor
public class FusedGemmSwiglu extends DynamicCustomOp {

    @Getter private double epsilon = 1e-5;
    @Getter private int numOutputs = 1;
    @Getter private boolean transposeB = false;

    /**
     * SameDiff constructor.
     */
    public FusedGemmSwiglu(SameDiff sameDiff, SDVariable input, SDVariable wGate, SDVariable wUp) {
        this(sameDiff, input, wGate, wUp, false);
    }

    /**
     * SameDiff constructor with optional transposeB (K-contiguous [N, K] weights + bit-exact SERIAL_FMA).
     */
    public FusedGemmSwiglu(SameDiff sameDiff, SDVariable input, SDVariable wGate, SDVariable wUp,
                           boolean transposeB) {
        super(null, sameDiff, new SDVariable[]{input, wGate, wUp}, false);
        this.transposeB = transposeB;
        if (transposeB) {
            addIArgument(1L);
        }
    }

    /**
     * SameDiff constructor with fused SkipRMSNorm prologue and optional hidden output.
     */
    public FusedGemmSwiglu(SameDiff sameDiff, SDVariable input, SDVariable wGate, SDVariable wUp,
                           SDVariable skip, SDVariable gamma, double epsilon, int numOutputs) {
        this(sameDiff, input, wGate, wUp, skip, gamma, epsilon, numOutputs, false);
    }

    /**
     * SameDiff constructor with fused SkipRMSNorm prologue, optional hidden output, and optional transposeB.
     */
    public FusedGemmSwiglu(SameDiff sameDiff, SDVariable input, SDVariable wGate, SDVariable wUp,
                           SDVariable skip, SDVariable gamma, double epsilon, int numOutputs,
                           boolean transposeB) {
        super(null, sameDiff, new SDVariable[]{input, wGate, wUp, skip, gamma}, false);
        if (numOutputs != 1 && numOutputs != 2) {
            throw new IllegalArgumentException("fused_gemm_swiglu produces 1 or 2 outputs, got " + numOutputs);
        }
        this.epsilon = epsilon;
        this.numOutputs = numOutputs;
        this.transposeB = transposeB;
        addTArgument(epsilon);
        addBArgument(numOutputs == 2);
        if (transposeB) {
            addIArgument(1L);
        }
    }

    /**
     * INDArray convenience constructor without output.
     */
    public FusedGemmSwiglu(INDArray input, INDArray wGate, INDArray wUp) {
        this(input, wGate, wUp, null);
    }

    /**
     * INDArray constructor.
     */
    public FusedGemmSwiglu(INDArray input, INDArray wGate, INDArray wUp, INDArray output) {
        super(null, new INDArray[]{input, wGate, wUp},
                output != null ? new INDArray[]{output} : null);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (!tArguments.isEmpty()) {
            this.epsilon = tArguments.get(0);
        }
        if (!bArguments.isEmpty()) {
            this.numOutputs = bArguments.get(0) ? 2 : 1;
        }
        if (!iArguments.isEmpty()) {
            this.transposeB = iArguments.get(0) != 0L;
        }
    }

    @Override
    public String opName() {
        return "fused_gemm_swiglu";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        DataType dt = inputDataTypes.get(0);
        if (numOutputs > 1) {
            return Arrays.asList(dt, dt);
        }
        return Collections.singletonList(dt);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        // Use the fused backward op which recomputes intermediates internally
        return Arrays.asList(new FusedGemmSwigluBp(sameDiff, arg(0), arg(1), arg(2),
            gradients.get(0)).outputVariables());
    }

    @Override
    public int getNumOutputs() {
        return numOutputs;
    }
}
