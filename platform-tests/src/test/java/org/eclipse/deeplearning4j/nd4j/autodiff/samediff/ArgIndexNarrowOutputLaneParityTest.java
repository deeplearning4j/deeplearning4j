/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * An index reduction writing its position into a BOOL, narrow or BFLOAT16 output (argmax/argmin with D_ARG(0) BOOL,
 * INT8, INT16 or BFLOAT16). Every position here is below 256, so it is exact in BFLOAT16.
 *
 * <p>The shape function writes D_ARG(0)'s type, and native stores the folded INT64 position there as
 * {@code static_cast<Z>(position)}: BOOL is {@code position != 0}, a narrower integer keeps its low bits
 * (helpers/{cpu,cuda}/indexReductions argIndexInto). The KernelSpec index reduction stores the same value through each
 * lane's NARROW (KernelTemplates.h reduceFinalizeIsPredicate), so cpu_mlir, mlx, hexagon and openvino each compile
 * the cell and write native's cast position.
 *
 * <ul>
 *   <li>{@link #nativeWritesTheCastPosition}: native's narrow output is the INT64 position cast.</li>
 *   <li>{@link #laneMatchesNativeBitForBit}: every lane that takes the cell compiles it in the lane and matches native
 *       bit for bit. This is the evidence on every lane, and the only evidence on a lane whose emission probe is
 *       retired (ADR-0202 CWU-4.2: cpu_mlir and hexagon), whose census cells are never dry-run emitted.</li>
 *   <li>{@link #censusHasNoIndexReductionEmissionDefect}: no such cell of a lane the census still probes is an
 *       EMISSION_DEFECT.</li>
 * </ul>
 */
class ArgIndexNarrowOutputLaneParityTest {
    private static final List<LaneUnderTest> LANES = Arrays.asList(LaneUnderTest.CPU_MLIR, LaneUnderTest.MLX,
            LaneUnderTest.OPENVINO, LaneUnderTest.HEXAGON);
    private static final String[] OPS = {"argmax", "argmin"};
    private static final DataType[] INPUT_TYPES = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE};
    // BFLOAT16: the position narrowed into a float output whose integer->BFLOAT16 conversion is the round-to-odd
    // composition, which reads the source at its declared INT64 width (MLX held argmax's uint32 pick there).
    private static final DataType[] OUTPUT_TYPES = {DataType.BOOL, DataType.INT8, DataType.INT16, DataType.BFLOAT16};

    /** One reduction: the input shape and the reduced axes (none: the whole array). */
    static final class Reduction {
        final long[] shape;
        final long[] dims;

        Reduction(long[] shape, long... dims) {
            this.shape = shape;
            this.dims = dims;
        }

        long[] outputShape() {
            if (dims.length == 0) return new long[0];
            final List<Long> kept = new ArrayList<>();
            for (int axis = 0; axis < shape.length; axis++) {
                boolean reduced = false;
                for (long d : dims) reduced |= (d < 0 ? d + shape.length : d) == axis;
                if (!reduced) kept.add(shape[axis]);
            }
            final long[] out = new long[kept.size()];
            for (int i = 0; i < out.length; i++) out[i] = kept.get(i);
            return out;
        }

        @Override
        public String toString() {
            return Arrays.toString(shape) + " dims " + Arrays.toString(dims);
        }
    }

    private static List<Reduction> reductions() {
        return Arrays.asList(new Reduction(new long[] {3, 5}, 1), new Reduction(new long[] {3, 5}, 0),
                new Reduction(new long[] {2, 3, 4}, -1), new Reduction(new long[] {3, 5}));
    }

    static Stream<Arguments> nativeCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (String op : OPS)
            for (DataType in : INPUT_TYPES)
                for (DataType out : OUTPUT_TYPES)
                    for (Reduction r : reductions()) cases.add(Arguments.of(op, in, out, r));
        return cases.stream();
    }

    static Stream<Arguments> laneCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (String op : OPS)
                for (DataType in : INPUT_TYPES)
                    for (DataType out : OUTPUT_TYPES)
                        for (Reduction r : reductions()) cases.add(Arguments.of(lane, op, in, out, r));
        return cases.stream();
    }

    /** Interior NaNs and ties, so the first-NaN and lowest-index rules both decide positions, most of them nonzero. */
    private static INDArray input(DataType type, long[] shape) {
        final int length = (int) IsMaxCompositeRecipeTest.length(shape);
        final double[] values = IsMaxCompositeRecipeTest.values(length, IsMaxCompositeRecipeTest.Pattern.NAN);
        return IsMaxCompositeRecipeTest.input(values, type, shape, IsMaxCompositeRecipeTest.Layout.C);
    }

    /** Native {@code op} with the platform helpers off, its output requested at {@code outType} through D_ARG(0). */
    private static INDArray nativeArgIndex(String op, INDArray x, Reduction r, DataType outType) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            final INDArray z = Nd4j.create(outType, r.outputShape());
            final DynamicCustomOp call =
                    DynamicCustomOp.builder(op).addInputs(x).addOutputs(z).addIntegerArguments(r.dims).build();
            call.addDArgument(outType);
            Nd4j.exec(call);
            return z;
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    @ParameterizedTest(name = "native/{0}/{1}->{2}/{3}")
    @MethodSource("nativeCases")
    void nativeWritesTheCastPosition(String op, DataType inType, DataType outType, Reduction r) {
        final INDArray x = input(inType, r.shape);
        final INDArray positions = nativeArgIndex(op, x, r, DataType.INT64);
        final INDArray narrow = nativeArgIndex(op, x, r, outType);
        assertEquals(outType, narrow.dataType());
        KernelCatalogComparison.assertBitExact("native/" + op + "/" + inType + "->" + outType + "/" + r,
                positions.castTo(outType), narrow);
    }

    @ParameterizedTest(name = "{0}/{1}/{2}->{3}/{4}")
    @MethodSource("laneCases")
    void laneMatchesNativeBitForBit(LaneUnderTest lane, String op, DataType inType, DataType outType, Reduction r) {
        assertNotEquals("EMISSION_DEFECT", lane.coverageVerdict(op, inType, outType),
                lane + " " + op + " " + inType + ">" + outType + ": " + lane.coverageCause(op, inType, outType));
        lane.requireRunnable();
        assumeTrue(lane.takes(op, inType, outType), lane + " does not take " + op + " at " + inType + ">" + outType
                + ": " + lane.coverageCause(op, inType, outType));
        final INDArray x = input(inType, r.shape);
        final String context = lane + "/" + op + "/" + inType + "->" + outType + "/" + r;
        final INDArray expected = nativeArgIndex(op, x, r, outType);

        final List<DataType> outputTypes = Collections.singletonList(outType);
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                        | DspDiagnostics.FUSION | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            final SDVariable in = sd.placeHolder("in0", x.dataType(), x.shape());
            final Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put(in.name(), x);
            final DynamicCustomOp graphOp = new DynamicCustomOp(op, sd, new SDVariable[] {in}, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return outputTypes;
                }

                @Override
                public int getNumOutputs() {
                    return 1;
                }
            };
            if (r.dims.length > 0) graphOp.addIArgument(r.dims);
            graphOp.addDArgument(outType);
            final String name = graphOp.outputVariables()[0].name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            final Supplier<INDArray> run = () -> sd.output(feeds, name).get(name).dup();
            final INDArray actual = lane.executeInLane(sd, run, context);
            assertEquals(outType, actual.dataType(), context);
            KernelCatalogComparison.assertBitExact(context, expected, actual);
            lane.assertEmittedInLane(sd.dsp(), op, DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * No argmax/argmin/argamax/argamin cell whose output is BOOL or a narrow integer is an EMISSION_DEFECT on a lane
     * that shares the central index fold. Every census base is checked, not only the float inputs above. A lane whose
     * emission probe is retired (cpu_mlir, hexagon) reports no EMISSION_DEFECT by construction, so on those lanes
     * {@link #laneMatchesNativeBitForBit}'s real compile is what holds the cell.
     */
    @Test
    void censusHasNoIndexReductionEmissionDefect() {
        assumeTrue(LANES.stream().anyMatch(LaneUnderTest::available),
                "none of the narrow-output index-reduction census lanes " + LANES + " is built into this backend");
        final String[] rows = {"argmax", "argmin", "argamax", "argamin"};
        final DataType[] bases = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE, DataType.INT8,
                DataType.INT16, DataType.INT32, DataType.INT64, DataType.UINT8, DataType.UINT16, DataType.UINT32,
                DataType.UINT64};
        final DataType[] targets = {DataType.BOOL, DataType.INT8, DataType.INT16, DataType.UINT8, DataType.UINT16,
                DataType.BFLOAT16};
        final List<String> defects = new ArrayList<>();
        int cells = 0;
        for (LaneUnderTest lane : LANES)
            for (String row : rows)
                for (DataType base : bases)
                    for (DataType target : targets) {
                        final String verdict = lane.coverageVerdict(row, base, target);
                        if ("DECLINE".equals(verdict) && lane.coverageCause(row, base, target).startsWith("no COVERAGE cell"))
                            continue;
                        cells++;
                        if ("EMISSION_DEFECT".equals(verdict))
                            defects.add(lane + " " + row + " " + base + ">" + target + ": "
                                    + lane.coverageCause(row, base, target));
                    }
        assertTrue(cells > 0, "the census reports no narrow-output index-reduction cell on " + LANES);
        assertTrue(defects.isEmpty(), defects.size() + " of " + cells + " cells are EMISSION_DEFECT:\n"
                + String.join("\n", defects));
    }
}
