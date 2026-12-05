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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

/**
 * Reductions whose every reduced axis has extent 1, on every lane. The result holds the operand's
 * own elements, so a vendor reduction primitive sees source and destination of the same dimensions:
 * oneDNN's refuses that as an identity operation (reduction.cpp, "reduction primitive doesn't
 * support identity operation"), which the eager oneDNN helper met as a thrown primitive
 * descriptor. The catalog's sample call reduces a non-unit axis, so the shared parity cases make no
 * such call.
 *
 * <p>Each case is compared with the eager op on every stored byte over three executions. A lane
 * that neither compiles nor supplies the row is no case: the native op runs it.
 */
class UnitExtentReductionLaneParityTest {

    private static final List<String> ROWS =
            Arrays.asList("reduce_sum", "reduce_mean", "reduce_prod", "reduce_max", "reduce_min");

    /** shape, reduced axes */
    private static final long[][][] CALLS = {
            {{1, 9}, {0}},
            {{3, 1, 16}, {1}},
            {{1, 1, 5}, {0, 1}},
            {{4, 1}, {1}},
            {{1, 1}, {0, 1}},
    };

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (String row : ROWS)
                for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.HALF, DataType.DOUBLE, DataType.INT)) {
                    // A mean of integers is a floating result; the integer cells keep to the
                    // reductions whose result is the operand's own type.
                    if (row.equals("reduce_mean") && !dtype.isFPType()) continue;
                    for (long[][] call : CALLS)
                        for (boolean keepDims : new boolean[] {false, true})
                            cases.add(Arguments.of(lane, row, dtype, Arrays.toString(call[0]),
                                    Arrays.toString(call[1]), keepDims, call));
                }
        return cases.stream();
    }

    private static SDVariable reduce(SameDiff sd, String row, SDVariable x, boolean keepDims, long[] axes) {
        switch (row) {
            case "reduce_sum":
                return sd.sum(x, keepDims, axes);
            case "reduce_mean":
                return sd.mean(x, keepDims, axes);
            case "reduce_prod":
                return sd.prod(x, keepDims, axes);
            case "reduce_max":
                return sd.max(x, keepDims, axes);
            default:
                return sd.min(x, keepDims, axes);
        }
    }

    private static INDArray eager(String row, INDArray x, boolean keepDims, long[] axes) {
        switch (row) {
            case "reduce_sum":
                return x.sum(keepDims, axes);
            case "reduce_mean":
                return x.mean(keepDims, axes);
            case "reduce_prod":
                return x.prod(keepDims, axes);
            case "reduce_max":
                return x.max(keepDims, axes);
            default:
                return x.min(keepDims, axes);
        }
    }

    @ParameterizedTest(name = "{0}/{1}/{2}/shape={3}/axes={4}/keepDims={5}")
    @MethodSource("cases")
    @Tag("fast")
    void unitExtentReductionMatchesNative(LaneUnderTest lane, String row, DataType dtype, String shapeLabel,
                                          String axesLabel, boolean keepDims, long[][] call) {
        lane.requireRunnable();
        String context = lane + "/" + row + "/" + dtype + "/shape=" + shapeLabel + "/axes=" + axesLabel
                + "/keepDims=" + keepDims;
        String verdict = lane.coverageVerdict(row, dtype);
        Assumptions.assumeTrue("CENTRAL_TYPED_ADMISSION".equals(verdict) || "SUPPLY".equals(verdict), context
                + ": the lane does not take this row, the native op runs it (" + lane.coverageCause(row, dtype) + ")");
        long[] shape = call[0];
        long[] axes = call[1];
        int length = 1;
        for (long extent : shape) length *= (int) extent;
        Runnable restoreEnvironment = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", dtype, shape);
            SDVariable reduced = reduce(sd, row, x, keepDims, axes);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // Pinned before the first, compiling call (LaneUnderTest#pinBeforeFirstCompile): no other backend's
            // admission or emission probe runs on, or decides, this lane's case.
            pin = lane.pinBeforeFirstCompile(sd, context);
            for (int iteration = 0; iteration < 3; ++iteration) {
                double[] values = new double[length];
                for (int i = 0; i < length; ++i) values[i] = (i % 2 == 0 ? 1 : -1) * (i + 1.5 + iteration);
                INDArray operand = Nd4j.createFromArray(values).castTo(dtype).reshape(shape);
                INDArray expected = eager(row, operand.dup(), keepDims, axes);
                INDArray actual;
                try {
                    actual = sd.output(Collections.singletonMap("x", operand), reduced.name()).get(reduced.name());
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, null, context);
                }
                if (iteration == 0) {
                    List<String> declines = lane.selectForPlan(sd.dsp(), context);
                    Assertions.assertTrue(declines.isEmpty(), context + ": the lane declined a pinned segment: "
                            + declines);
                }
                Assertions.assertEquals(expected.dataType(), actual.dataType(), context + ": result type");
                Assertions.assertArrayEquals(expected.shape(), actual.shape(), context + ": result shape");
                Assertions.assertArrayEquals(expected.data().asBytes(), actual.data().asBytes(),
                        context + " at execution " + iteration + ": expected " + expected + " but the lane wrote "
                                + actual);
            }
        } finally {
            if (pin != null) pin.close();
            restoreEnvironment.run();
        }
    }
}
