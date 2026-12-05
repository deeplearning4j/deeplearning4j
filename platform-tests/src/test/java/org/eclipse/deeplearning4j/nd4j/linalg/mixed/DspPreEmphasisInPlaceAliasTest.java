/*
 *  ******************************************************************************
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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.audio.PreEmphasis;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Red rows for INC-2821bf6843d0: DSP's compile-time in-place aliasing (NativePlanCompiler.cpp, the aliasing pass) must
 * never alias pre_emphasis's output onto its input.
 *
 * <p>pre_emphasis computes output[i] = input[i] - c * input[i - 1] (helpers/cpu/audio.cpp preEmphasis_,
 * helpers/cuda/audio.cu preEmphasisKernel): every output element reads its input NEIGHBOUR. With the output aliased onto
 * the input, the CPU loop reads input[i - 1] after it has already been overwritten with output[i - 1]
 * (deterministically wrong), and on CUDA thread i races thread i - 1. OpDescriptor.h documents OP_TRAIT_OFFSET_READ as
 * exactly this property and states that the in-place aliasing pass vetoes it; on the old code pre_emphasis does not
 * declare the trait and the aliasing pass does not check it, so the slot is in-place fused.
 *
 * <p>Fails on the old code: (1) the plan reports the pre_emphasis slot in-place fused (deterministic, every backend),
 * and (2) on CPU the values differ from the eager reference.
 */
@Tag(TagNames.FULL_CI)
public class DspPreEmphasisInPlaceAliasTest {

    private static final double COEFFICIENT = 0.95;
    private static final int STEPS = 6;

    private final List<SameDiff> activeSds = new ArrayList<>();

    @AfterEach
    void close() {
        for (SameDiff sd : activeSds) sd.close();
        activeSds.clear();
    }

    public static Stream<Arguments> cases() {
        List<Arguments> arguments = new ArrayList<>();
        // pre_emphasis DECLARE_TYPES: ALL_FLOATS.
        DataType[] types = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
        // [batch, samples]: a single short row, and several rows longer than one CUDA block that are not a multiple
        // of the block size.
        long[][] shapes = {{1, 64}, {3, 4099}};
        for (DataType type : types)
            for (long[] shape : shapes)
                arguments.add(Arguments.of(type + "/" + shape[0] + "x" + shape[1], type, shape));
        return arguments.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    public void preEmphasisIsNeverAliasedOntoItsInput(String name, DataType type, long[] shape) {
        SameDiff sd = SameDiff.create();
        activeSds.add(sd);
        SDVariable x = sd.placeHolder("x", type, shape);
        // A single-consumer intermediate producer: exactly the source the aliasing pass would reuse.
        SDVariable scaled = x.mul("scaled", 2.0);
        SDVariable out = new PreEmphasis(sd, scaled, COEFFICIENT).outputVariable();
        String outName = out.name();
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

        DspDebugger debugger = DspDebugger.attach(sd);
        for (int step = 0; step < STEPS; step++) {
            INDArray input = Nd4j.linspace(1 + step, 2 + step, shape[0] * shape[1], DataType.DOUBLE)
                    .reshape('c', shape).castTo(type);
            INDArray expected = Nd4j.exec(new PreEmphasis(input.mul(2.0), COEFFICIENT))[0]
                    .castTo(DataType.DOUBLE);
            INDArray actual = sd.output(Map.of("x", input), outName).get(outName).dup().castTo(DataType.DOUBLE);
            assertClose(name + " step=" + step, type, expected, actual);

            if (step == 0) assertNotAliased(name, debugger.analyzePlan());
        }
    }

    private static void assertNotAliased(String name, DspDebugger.PlanReport report) {
        assertTrue(report.errorMessage == null, name + ": plan not compiled: " + report.errorMessage);
        boolean found = false;
        for (DspDebugger.SlotInfo slot : report.slots) {
            if (!"pre_emphasis".equals(slot.opName)) continue;
            found = true;
            assertFalse(slot.isInPlaceFused(),
                    name + ": pre_emphasis slot " + slot.index + " is in-place fused although it reads input[i-1]");
        }
        assertTrue(found, name + ": the plan has no pre_emphasis slot: " + report.slots);
    }

    private static void assertClose(String context, DataType type, INDArray expected, INDArray actual) {
        double tolerance = type == DataType.DOUBLE ? 1e-12 : type == DataType.FLOAT ? 1e-5 : 2e-2;
        double[] e = expected.dup('c').data().asDouble();
        double[] a = actual.dup('c').data().asDouble();
        assertEquals(e.length, a.length, context + ": length");
        for (int i = 0; i < e.length; i++) {
            double scale = Math.max(1.0, Math.abs(e[i]));
            if (Math.abs(e[i] - a[i]) > tolerance * scale)
                fail(context + ": first mismatch at flat index " + i + " expected=" + e[i] + " actual=" + a[i]);
        }
    }
}
