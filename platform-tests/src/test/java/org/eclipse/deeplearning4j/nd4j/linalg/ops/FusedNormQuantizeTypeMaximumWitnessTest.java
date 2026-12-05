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

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * ADR-0184 Q2 ruling C, the fast witness: a RowGraph's typeMaximum binding admits exactly the code types native
 * fused_norm_quantize quantizes onto. Each (input, codes) cell asks the production dispatcher which of the row's graphs
 * takes the call ({@link KernelSpecContract#selectedRowGraph}, the JNI entry kernelSpecSelectedRowGraph). The graphs'
 * operandExtent rule is rowGraphTypeMaximumDefect, so symmetricGridAccumulator decides it, the selection native's own
 * quantizer makes. The test then runs native fused_norm_quantize on the same call: a graph is selected exactly when
 * native runs. It builds no conformance report; the bound values themselves are pinned by
 * KernelPrimitiveConformanceTest#typeMaximumRuleAgreesWithNativeFusedNormQuantize (the full report) and by
 * {@link FusedNormQuantizeCodesContractTest}'s exact oracle.
 */
public class FusedNormQuantizeTypeMaximumWitnessTest extends BaseNd4jTestWithBackends {

    private static final DataType[] INPUTS = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
    // Every signed integer and floating code type: FLOAT32-accumulating inputs quantize INT, LONG and DOUBLE codes in
    // the DOUBLE accumulator symmetricGridAccumulator selects.
    private static final List<DataType> ADMITTED = Arrays.asList(DataType.BYTE, DataType.SHORT, DataType.INT,
            DataType.LONG, DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE, DataType.FLOAT8,
            DataType.FLOAT8_E5M2);
    // No symmetric grid at all.
    private static final List<DataType> REFUSED = Arrays.asList(DataType.BOOL, DataType.UBYTE, DataType.UINT16,
            DataType.UINT32, DataType.UINT64);

    private static final long ROWS = 2;
    private static final long FEATURES = 4;

    @Override
    public char ordering() {
        return 'c';
    }

    private static KernelSpecContract.RowGraphSelection selection(DataType input, DataType codes) {
        KernelSpecContract.RowCall call = new KernelSpecContract.RowCall(new DataType[] {input, input},
                new long[][] {{ROWS, FEATURES}, {FEATURES}}, new long[][] {null, null}, new double[0],
                new long[] {0}, new DataType[] {codes, input});
        return KernelSpecContract.selectedRowGraph("fused_norm_quantize", call);
    }

    private static String nativeRun(DataType input, DataType codes) {
        INDArray x = Nd4j.linspace(-2.0, 2.0, ROWS * FEATURES, DataType.DOUBLE).reshape(ROWS, FEATURES).castTo(input);
        INDArray gamma = Nd4j.ones(DataType.DOUBLE, FEATURES).castTo(input);
        DynamicCustomOp op = DynamicCustomOp.builder("fused_norm_quantize").addInputs(x, gamma)
                .addIntegerArguments(0).build();
        op.addDArgument(codes);
        try {
            INDArray[] out = Nd4j.exec(op);
            return out[0].dataType() == codes ? "" : "codes written at " + out[0].dataType();
        } catch (RuntimeException e) {
            return "THREW: " + e.getMessage();
        }
    }

    @Test
    @Tag("fast")
    @Timeout(120)
    public void typeMaximumSelectionAgreesWithNativeOnEveryCell() {
        List<String> failures = new ArrayList<>();
        List<DataType> codeTypes = new ArrayList<>(ADMITTED);
        codeTypes.addAll(REFUSED);
        for (DataType input : INPUTS) {
            for (DataType codes : codeTypes) {
                String cell = codes + "/" + input;
                KernelSpecContract.RowGraphSelection selected;
                try {
                    selected = selection(input, codes);
                } catch (RuntimeException e) {
                    failures.add(cell + ": the dispatcher cannot decide the call: " + e.getMessage());
                    continue;
                }
                String run = nativeRun(input, codes);
                boolean ran = run.isEmpty();
                if (selected.isSelected() != ran)
                    failures.add(cell + ": DISAGREE, graph " + (selected.isSelected() ? selected.getToken()
                            : "none (" + selected.getNativeReason() + ")") + ", native " + (ran ? "RAN" : run));
                boolean admitted = ADMITTED.contains(codes);
                if (ran != admitted)
                    failures.add(cell + ": native " + (ran ? "RAN" : run) + ", expected "
                            + (admitted ? "to run (a symmetric grid, widened where needed)" : "a refusal (no symmetric grid)"));
            }
        }
        if (!failures.isEmpty()) fail(String.join("\n", failures));
    }
}
