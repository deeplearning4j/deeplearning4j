/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * MLIR integers are signless, so an unsigned tensor reaches the Triton emitters as the same iN as a signed one.
 * Every case holds a value whose result differs between unsigned and signed interpretation of its bits (a byte of
 * 200 is -56 signed). The native kernels compute on the unsigned C++ type and are the reference: a compiled section
 * must return the same values through warmup, freeze, and replay. The signed controls run the same graphs on signed
 * types with in-range values and must still compile with Triton, so admission stays exact.
 */
@Tag("dsp")
class TritonUnsignedSemanticsTest {
    private static final int STEPS = 20;
    private static final String INCLUDE_TYPES = "ELEMENTWISE,REDUCTION";

    static Stream<Arguments> unsignedCases() {
        List<OpCase> cases = new ArrayList<>();
        cases.add(OpCase.binary("uint8 maximum", DataType.UBYTE, (sd, x, y) -> sd.math.max("out", x, y),
                new long[]{200, 3, 128, 0}, new long[]{3, 200, 127, 255}, new long[]{200, 200, 128, 255}));
        cases.add(OpCase.binary("uint64 maximum", DataType.UINT64, (sd, x, y) -> sd.math.max("out", x, y),
                new long[]{Long.MIN_VALUE + 1, 1}, new long[]{1, 2}, new long[]{Long.MIN_VALUE + 1, 2}));
        // Signed: -56 / 3 = -18 (238) and -1 / 2 = 0.
        cases.add(OpCase.binary("uint8 divide", DataType.UBYTE, (sd, x, y) -> x.div("out", y),
                new long[]{200, 255, 9}, new long[]{3, 2, 3}, new long[]{66, 127, 3}));
        cases.add(OpCase.binary("uint32 greater", DataType.UINT32, (sd, x, y) -> x.gt("out", y),
                new long[]{3000000000L, 1, 2147483648L}, new long[]{1, 3000000000L, 2147483647L},
                new long[]{1, 0, 1}));
        cases.add(OpCase.binary("uint8 less", DataType.UBYTE, (sd, x, y) -> x.lt("out", y),
                new long[]{200, 5}, new long[]{100, 6}, new long[]{0, 1}));
        // Signed: 40000 is -25536 = 7 * -3648, so floormod gives 0; 65535 is -1, so floormod 10 gives 9.
        cases.add(OpCase.binary("uint16 floormod", DataType.UINT16, (sd, x, y) -> sd.math.floorMod("out", x, y),
                new long[]{40000, 65535, 7}, new long[]{7, 10, 7}, new long[]{2, 5, 0}));
        // Signed: the rows would reduce to 3 and 100.
        cases.add(OpCase.reduction("uint8 reduce max", DataType.UBYTE, (sd, x, y) -> x.max("out", false, 1),
                new long[]{200, 3, 100, 255}, new long[]{2, 2}, new long[]{200, 255}));
        return cases.stream().map(c -> Arguments.of(Named.of(c.name, c)));
    }

    static Stream<Arguments> signedControls() {
        List<OpCase> cases = new ArrayList<>();
        cases.add(OpCase.binary("int8 maximum", DataType.BYTE, (sd, x, y) -> sd.math.max("out", x, y),
                new long[]{100, 3, -128, 0}, new long[]{3, 100, 127, -1}, new long[]{100, 100, 127, 0}));
        cases.add(OpCase.binary("int32 divide", DataType.INT, (sd, x, y) -> x.div("out", y),
                new long[]{200, -255, 9}, new long[]{3, 2, 3}, new long[]{66, -127, 3}));
        cases.add(OpCase.binary("int32 greater", DataType.INT, (sd, x, y) -> x.gt("out", y),
                new long[]{3, -1, 2147483647L}, new long[]{1, 3, -2147483648L}, new long[]{1, 0, 1}));
        cases.add(OpCase.binary("int16 floormod", DataType.SHORT, (sd, x, y) -> sd.math.floorMod("out", x, y),
                new long[]{30000, -1, 7}, new long[]{7, 10, 7}, new long[]{5, 9, 0}));
        cases.add(OpCase.reduction("int8 reduce max", DataType.BYTE, (sd, x, y) -> x.max("out", false, 1),
                new long[]{100, 3, -100, 127}, new long[]{2, 2}, new long[]{100, 127}));
        return cases.stream().map(c -> Arguments.of(Named.of(c.name, c)));
    }

    @ParameterizedTest
    @MethodSource("unsignedCases")
    void tritonKeepsNativeUnsignedValues(OpCase c) {
        runAgainstNative(c, false);
    }

    @ParameterizedTest
    @MethodSource("signedControls")
    void signedControlsCompileWithTriton(OpCase c) {
        runAgainstNative(c, true);
    }

    private static void runAgainstNative(OpCase c, boolean requireTriton) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(),
                "Triton graph compilation is not available");
        Environment environment = Nd4j.getEnvironment();
        boolean compileAllBefore = environment.tritonCompileAll();
        String includeTypesBefore = environment.tritonIncludeTypes();
        Map<String, INDArray> inputs = c.inputs();
        try {
            try (SameDiff nativeGraph = c.graph()) {
                nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                for (int step = 0; step < 3; step++) {
                    assertValues(c, nativeGraph.output(inputs, "out").get("out"), "SLOT_BY_SLOT step " + step);
                }
            }

            environment.setTritonCompileAll(true);
            environment.setTritonIncludeTypes(INCLUDE_TYPES);
            try (SameDiff tritonGraph = c.graph()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < STEPS; step++) {
                    assertValues(c, tritonGraph.output(inputs, "out").get("out"), "TRITON step " + step);
                }
                String context = c.name + " TRITON";
                if (requireTriton) {
                    String expectedTritonBackend = Nd4j.getEnvironment().isCPU() ? "Triton CPU" : "Triton GPU";
                    DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, expectedTritonBackend, context);
                }
                DspPlanAssertions.assertPhaseReached(tritonGraph, PlanPhase.SHAPES_FROZEN,
                        context + " after " + STEPS + " steps");
                DspPlanAssertions.assertNoPhaseContractViolations(tritonGraph, context);
            }
        } finally {
            environment.setTritonCompileAll(compileAllBefore);
            environment.setTritonIncludeTypes(includeTypesBefore);
            for (INDArray input : inputs.values()) input.close();
        }
    }

    private static void assertValues(OpCase c, INDArray output, String path) {
        assertEquals(c.outputType(), output.dataType(), c.name + " " + path + ": output type");
        assertEquals(c.expected.length, output.length(), c.name + " " + path + ": output length");
        for (int i = 0; i < c.expected.length; i++) {
            assertEquals(c.expected[i], output.getLong(i), c.name + " " + path + " element " + i);
        }
    }

    @FunctionalInterface
    interface GraphBuilder {
        SDVariable build(SameDiff sd, SDVariable x, SDVariable y);
    }

    static final class OpCase {
        final String name;
        final DataType type;
        final GraphBuilder builder;
        final long[] x;
        final long[] y;
        final long[] xShape;
        final long[] expected;
        final boolean comparison;

        private OpCase(String name, DataType type, GraphBuilder builder, long[] x, long[] y, long[] xShape,
                       long[] expected, boolean comparison) {
            this.name = name;
            this.type = type;
            this.builder = builder;
            this.x = x;
            this.y = y;
            this.xShape = xShape;
            this.expected = expected;
            this.comparison = comparison;
        }

        static OpCase binary(String name, DataType type, GraphBuilder builder, long[] x, long[] y, long[] expected) {
            if (x.length != y.length || x.length != expected.length) {
                throw new IllegalArgumentException(name + ": operand and result lengths differ");
            }
            boolean comparison = name.contains("greater") || name.contains("less");
            return new OpCase(name, type, builder, x, y, new long[]{x.length}, expected, comparison);
        }

        static OpCase reduction(String name, DataType type, GraphBuilder builder, long[] x, long[] shape,
                                long[] expected) {
            return new OpCase(name, type, builder, x, null, shape, expected, false);
        }

        DataType outputType() {
            return comparison ? DataType.BOOL : type;
        }

        SameDiff graph() {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.placeHolder("x", type, xShape);
            SDVariable yVar = y == null ? null : sd.placeHolder("y", type, y.length);
            builder.build(sd, xVar, yVar);
            return sd;
        }

        /** LONG -> narrower integer casts keep the low bits, so each operand holds exactly the listed bits. */
        Map<String, INDArray> inputs() {
            Map<String, INDArray> inputs = new HashMap<>();
            inputs.put("x", operand(x, xShape));
            if (y != null) inputs.put("y", operand(y, new long[]{y.length}));
            for (Map.Entry<String, INDArray> entry : inputs.entrySet()) {
                long[] values = entry.getKey().equals("x") ? x : y;
                for (int i = 0; i < values.length; i++) {
                    assertEquals(values[i], entry.getValue().getLong(i), name + " " + entry.getKey() + "[" + i + "]");
                }
            }
            return inputs;
        }

        private INDArray operand(long[] values, long[] shape) {
            try (INDArray wide = Nd4j.createFromArray(values.clone())) {
                INDArray shaped = wide.reshape(shape);
                return type == DataType.LONG ? shaped.dup() : shaped.castTo(type);
            }
        }
    }
}
