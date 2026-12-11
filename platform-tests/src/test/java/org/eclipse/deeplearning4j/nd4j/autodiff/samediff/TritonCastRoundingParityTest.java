/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The cast op stores {@code static_cast<Z>(x)} (helpers/{cpu,cuda}/assign). types/float16.h and types/bfloat16.h
 * narrow a double, and bfloat16 also an integer of 32 bits or more, through the float rounded to odd
 * (types/round_to_odd.h, {@code sd::floatForNarrowing}), so the 16-bit result is rounded once. Narrower integers
 * are exact in float, and {@code static_cast<float>(int64_t)} rounds once. Each case holds an input whose result
 * differs between that single rounding and a round-to-nearest float detour (double rounding), so the native test
 * proves the discriminator bites and the Triton test proves the compiled cast keeps the native raw bits through
 * warmup, freeze, and replay.
 */
@Tag("dsp")
class TritonCastRoundingParityTest {
    private static final int TRITON_STEPS = 20;

    static Stream<Arguments> cases() {
        List<CastCase> cases = new ArrayList<>();
        // A round-to-nearest f64 -> f32 detour turns 1 + 2^-11 + 2^-30 into the half-precision tie 1 + 2^-11, which
        // rounds to even (1.0). Rounded to odd the float is 1 + 2^-11 + 2^-23, past the tie, so native gives
        // 1 + 2^-10 like a direct rounding. Same for the subnormal tie 2^-25 (2^-24, not 0).
        cases.add(CastCase.floating(DataType.DOUBLE, DataType.HALF,
                new double[]{1 + 0x1p-11 + 0x1p-30, -(1 + 0x1p-11 + 0x1p-30), 0x1p-25 + 0x1p-60, 0.5, -2.75, 65504.0},
                new double[]{1 + 0x1p-10, -(1 + 0x1p-10), 0x1p-24, 0.5, -2.75, 65504.0}));
        cases.add(CastCase.floating(DataType.DOUBLE, DataType.BFLOAT16,
                new double[]{1 + 0x1p-8 + 0x1p-30, -(1 + 0x1p-8 + 0x1p-30), 3 + 0x1p-7 + 0x1p-35, 0.15625},
                new double[]{1 + 0x1p-7, -(1 + 0x1p-7), 3 + 0x1p-6, 0.15625}));
        // One rounding: an i64 -> f64 -> f32 detour turns 2^53 + 2^29 + 1 into the f32 tie 2^53 + 2^29 -> 2^53.
        cases.add(CastCase.integer(DataType.LONG, DataType.FLOAT,
                new long[]{(1L << 53) + (1L << 29) + 1, -((1L << 53) + (1L << 29) + 1), Long.MAX_VALUE,
                        (1L << 24) + 1, 123456789L},
                new double[]{0x1p53 + 0x1p30, -(0x1p53 + 0x1p30), 0x1p63, 0x1p24, 123456792.0}));
        // A round-to-nearest float detour turns 2^24 + 2^16 + 1 into 2^24 + 2^16, a bfloat16 tie -> 2^24. Rounded to
        // odd the float is 2^24 + 2^16 + 2, past the tie, so native gives 2^24 + 2^17 like a direct rounding.
        cases.add(CastCase.integer(DataType.INT, DataType.BFLOAT16,
                new long[]{(1L << 24) + (1L << 16) + 1, -((1L << 24) + (1L << 16) + 1), 7, -129},
                new double[]{0x1p24 + 0x1p17, -(0x1p24 + 0x1p17), 7.0, -129.0}));
        cases.add(CastCase.integer(DataType.LONG, DataType.BFLOAT16,
                new long[]{(1L << 24) + (1L << 16) + 1, (1L << 40) + (1L << 32) + 1, -5},
                new double[]{0x1p24 + 0x1p17, 0x1p40 + 0x1p33, -5.0}));
        cases.add(CastCase.integer(DataType.UINT32, DataType.BFLOAT16,
                new long[]{(1L << 24) + (1L << 16) + 1, 4294967295L, 255},
                new double[]{0x1p24 + 0x1p17, 0x1p32, 255.0}));
        // 2^62 + 2^54 + 1 rounds to the float 2^62 + 2^54, a bfloat16 tie -> 2^62; rounded to odd it stays past it.
        cases.add(CastCase.integer(DataType.UINT64, DataType.BFLOAT16,
                new long[]{(1L << 24) + (1L << 16) + 1, (1L << 62) + (1L << 54) + 1, 9},
                new double[]{0x1p24 + 0x1p17, 0x1p62 + 0x1p55, 9.0}));
        cases.add(CastCase.integer(DataType.INT, DataType.HALF,
                new long[]{2049, 70000, -3},
                new double[]{2048.0, Double.POSITIVE_INFINITY, -3.0}));
        // 16-bit integers are values, not bit patterns.
        cases.add(CastCase.integer(DataType.SHORT, DataType.HALF,
                new long[]{3, -2049, 32767},
                new double[]{3.0, -2048.0, 32768.0}));
        cases.add(CastCase.integer(DataType.SHORT, DataType.BFLOAT16,
                new long[]{3, -7, 32767},
                new double[]{3.0, -7.0, 32768.0}));
        cases.add(CastCase.integer(DataType.UINT16, DataType.HALF,
                new long[]{3, 2049, 65535},
                new double[]{3.0, 2048.0, Double.POSITIVE_INFINITY}));
        cases.add(CastCase.integer(DataType.UINT16, DataType.BFLOAT16,
                new long[]{3, 65535},
                new double[]{3.0, 65536.0}));
        cases.add(CastCase.integer(DataType.BYTE, DataType.BFLOAT16,
                new long[]{-128, 127, 3},
                new double[]{-128.0, 127.0, 3.0}));
        cases.add(CastCase.integer(DataType.UBYTE, DataType.HALF,
                new long[]{255, 3},
                new double[]{255.0, 3.0}));
        // IDENTITY (ADR-0141): source and target dtype are the same, so
        // kernelspec::castProgram resolves CastStep::IDENTITY and the value passes
        // through unchanged -- never a redundant narrow-to-self through
        // tokenNarrow/castTo, which could round even at equal width. -0.0 is
        // included because a real round trip through a narrower or wider format
        // can normalize a signed zero; IDENTITY must not.
        cases.add(CastCase.floating(DataType.FLOAT, DataType.FLOAT,
                new double[]{1.5, -0.0, 3.25, -12345.0},
                new double[]{1.5, -0.0, 3.25, -12345.0}));
        cases.add(CastCase.integer(DataType.INT, DataType.INT,
                new long[]{7, -7, Integer.MIN_VALUE, Integer.MAX_VALUE},
                new double[]{7.0, -7.0, (double) Integer.MIN_VALUE, (double) Integer.MAX_VALUE}));
        // Saturating real -> integer (ADR-0141): emitDtypeCast's own hand-written
        // float -> narrow (<32-bit) integer branch follows the shared rule
        // (types/saturating_cast.h) every other cast path follows: NaN -> 0, clamp to
        // the destination range, +-inf saturates, rather than FPToSIOp+TruncIOp
        // (wrap/truncate). BYTE/UBYTE are exactly the <32-bit destinations a
        // divergent branch would mishandle; these two catch a regression into that
        // divergence. DOUBLE source avoids a float32-storage rounding detour on the
        // way in, so assertStored's exact-bits check is about the saturating cast only.
        cases.add(CastCase.floating(DataType.DOUBLE, DataType.BYTE,
                new double[]{200.0, -200.0, Double.NaN, 100.0, -100.0},
                new double[]{127.0, -128.0, 0.0, 100.0, -100.0}));
        cases.add(CastCase.floating(DataType.DOUBLE, DataType.UBYTE,
                new double[]{300.0, -50.0, Double.NaN, 100.0},
                new double[]{255.0, 0.0, 0.0, 100.0}));
        return cases.stream().map(c -> Arguments.of(Named.of(c.source + "->" + c.target, c)));
    }

    @ParameterizedTest
    @MethodSource("cases")
    void nativeCastRoundsLikeTheTypeConstructors(CastCase c) {
        try (INDArray input = c.input()) {
            assertEquals(c.source, input.dataType(), "input type");
            assertStored(c, input, "source values must be stored exactly");
            INDArray direct = input.castTo(c.target);
            try {
                assertRounded(c, direct, "INDArray.castTo");
            } finally {
                if (direct != input) direct.close();
            }
            try (SameDiff graph = castGraph(c)) {
                graph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                for (int step = 0; step < 3; step++) {
                    assertRounded(c, graph.output(Map.of("input", input), "output").get("output"),
                            "SLOT_BY_SLOT step " + step);
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("cases")
    void tritonCastKeepsTheNativeRawBits(CastCase c) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(),
                "Triton graph compilation is not available");
        Environment environment = Nd4j.getEnvironment();
        boolean compileAllBefore = environment.tritonCompileAll();
        String includeTypesBefore = environment.tritonIncludeTypes();
        try (INDArray input = c.input()) {
            INDArray reference;
            try (SameDiff nativeGraph = castGraph(c)) {
                nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                reference = nativeGraph.output(Map.of("input", input), "output").get("output").dup();
            }
            assertRounded(c, reference, "native reference");

            environment.setTritonCompileAll(true);
            environment.setTritonIncludeTypes("ELEMENTWISE");
            try (SameDiff tritonGraph = castGraph(c)) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = tritonGraph.output(Map.of("input", input), "output").get("output");
                    assertEquals(c.target, actual.dataType(), "TRITON step " + step + " output type");
                    for (int i = 0; i < c.expected.length; i++) {
                        long nativeBits = Double.doubleToRawLongBits(reference.getDouble(i));
                        long tritonBits = Double.doubleToRawLongBits(actual.getDouble(i));
                        assertEquals(nativeBits, tritonBits, c + " TRITON step " + step + " element " + i
                                + ": native " + reference.getDouble(i) + ", triton " + actual.getDouble(i));
                    }
                }
                String context = c + " TRITON cast";
                DspPlanAssertions.assertOpPresentInPlan(tritonGraph, "cast", context);
                String expectedTritonBackend = Nd4j.getEnvironment().isCPU() ? "Triton CPU" : "Triton GPU";
                DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, expectedTritonBackend, context);
                DspPlanAssertions.assertPhaseReached(tritonGraph, PlanPhase.SHAPES_FROZEN,
                        context + " after " + TRITON_STEPS + " steps");
                DspPlanAssertions.assertNoPhaseContractViolations(tritonGraph, context);
            } finally {
                reference.close();
            }
        } finally {
            environment.setTritonCompileAll(compileAllBefore);
            environment.setTritonIncludeTypes(includeTypesBefore);
        }
    }

    private static SameDiff castGraph(CastCase c) {
        SameDiff graph = SameDiff.create();
        graph.placeHolder("input", c.source, c.expected.length).castTo("output", c.target);
        return graph;
    }

    private static void assertRounded(CastCase c, INDArray output, String path) {
        assertEquals(c.target, output.dataType(), c + " " + path + ": output type");
        assertEquals(c.expected.length, output.length(), c + " " + path + ": output length");
        for (int i = 0; i < c.expected.length; i++) {
            double actual = output.getDouble(i);
            assertEquals(Double.doubleToRawLongBits(c.expected[i]), Double.doubleToRawLongBits(actual),
                    c + " " + path + " element " + i + " (" + c.describeInput(i) + "): expected " + c.expected[i]
                            + ", got " + actual);
        }
    }

    /** The integer inputs travel through a LONG -> source cast; this proves they arrive unchanged. */
    private static void assertStored(CastCase c, INDArray input, String message) {
        for (int i = 0; i < c.expected.length; i++) {
            if (c.integers != null) {
                assertEquals(c.integers[i], input.getLong(i), c + " element " + i + ": " + message);
            } else {
                assertEquals(Double.doubleToRawLongBits(c.floats[i]), Double.doubleToRawLongBits(input.getDouble(i)),
                        c + " element " + i + ": " + message);
            }
        }
    }

    static final class CastCase {
        final DataType source;
        final DataType target;
        final long[] integers;
        final double[] floats;
        final double[] expected;

        private CastCase(DataType source, DataType target, long[] integers, double[] floats, double[] expected) {
            this.source = source;
            this.target = target;
            this.integers = integers;
            this.floats = floats;
            this.expected = expected;
            int inputs = integers != null ? integers.length : floats.length;
            if (inputs != expected.length) {
                throw new IllegalArgumentException(this + ": " + inputs + " inputs, " + expected.length + " results");
            }
        }

        static CastCase integer(DataType source, DataType target, long[] values, double[] expected) {
            return new CastCase(source, target, values, null, expected);
        }

        static CastCase floating(DataType source, DataType target, double[] values, double[] expected) {
            return new CastCase(source, target, null, values, expected);
        }

        INDArray input() {
            if (floats != null) return Nd4j.createFromArray(floats.clone()).castTo(source);
            try (INDArray wide = Nd4j.createFromArray(integers.clone())) {
                return source == DataType.LONG ? wide.dup() : wide.castTo(source);
            }
        }

        String describeInput(int i) {
            return integers != null ? Long.toString(integers[i]) : Double.toString(floats[i]);
        }

        @Override
        public String toString() {
            return source + "->" + target;
        }
    }
}
