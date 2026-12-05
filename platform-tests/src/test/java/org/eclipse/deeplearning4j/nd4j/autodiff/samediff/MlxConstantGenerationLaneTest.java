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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.LinkedHashMap;
import java.util.Map;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.shape.Linspace;
import org.nd4j.linalg.api.ops.impl.shape.Rank;
import org.nd4j.linalg.api.ops.impl.shape.Shape;
import org.nd4j.linalg.api.ops.impl.shape.Size;
import org.nd4j.linalg.api.ops.impl.shape.SizeAt;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * MLX kernel-expr lane parity for the CONSTANT_GENERATION op family documented on
 * {@code MlxGraphBackend} -- the sibling of {@link MlxElementwiseReduceNormLaneTest}
 * (Phase 1/2) covering {@code MlxIRBuilder::emitConstantGenOp} (Phase 2 constant
 * generation, ADR-0141 M5). Every branch of that emitter was rewritten to resolve the
 * slot's own shared {@code kernelspec::ArithmeticSequenceContract} /
 * {@code kernelspec::ConstantGenerationContract} (the same contracts the CPU-MLIR,
 * Vulkan and OpenVINO lanes also consume) rather than re-deriving operands from
 * {@code tArgs}/{@code iArgs} by hand, so this test exercises one case per contract
 * kind this lane admits: ARITHMETIC_SEQUENCE (range, across the integer/float/half
 * formula families), LINSPACE_LERP (lin_space), EYE (plain and batched), FILL
 * (create/ones_as/zeros_as), and the shape-metadata family (shape_of/rank/size/size_at,
 * each with an explicit D-arg dtype override). {@code min_max_datatype} and
 * {@code sequence_mask} are not covered here: {@code min_max_datatype} has no
 * SameDiff-graph-shaped native counterpart worth round-tripping through DSP in this
 * style, and {@code sequence_mask} is not in {@code MlxIRBuilder}'s structural-key table.
 *
 * <p>Each case builds a graph admitting the MLX lane and proves the compiled segment's
 * actual output, not merely its shape, matches helpers-off native eager bit for bit --
 * for the floating-point cases (including HALF, where the native CPU path rounds three
 * times: index-to-T, widen-multiply-narrow, widen-add-narrow) via raw IEEE bit pattern
 * equality after a lossless widen to float; for the integer cases via exact {@code long}
 * equality. DOUBLE compares raw 64-bit IEEE patterns, including singleton signed zero.
 * Typed lin_space endpoints exercise every native arithmetic storage dtype MLX holds;
 * shape-only *_as sources use NaN-filled F-order DOUBLE placeholders.
 *
 * <p>{@link #laneAvailableOnThisHost()} probes a plain contiguous add through the shared
 * DSP plan compiler exactly like {@link MlxElementwiseReduceNormLaneTest#laneAvailableOnThisHost},
 * so the skip here is a genuine build/host capability gap (MLX not compiled into this
 * binary, or {@code MlxGraphBackend::isAvailable()} returning false for this device)
 * rather than a stand-in for a real admission decision.
 *
 * <p>The MLX backend's registry identifier is the fixed string {@code "MLX Apple Silicon"}
 * regardless of the host it actually runs on (Metal, Linux CPU or CUDA) -- see
 * {@code MlxGraphBackend::name()} and the matching note on
 * {@link MlxElementwiseReduceNormLaneTest}'s {@code MLX} constant; only
 * {@code MlxGraphBackend}'s own diagnostics report the real backend.
 */
@Tag("dsp")
class MlxConstantGenerationLaneTest {

    private static final String MLX = "MLX Apple Silicon";

    enum Case {
        /** ARITHMETIC_SEQUENCE: exact integer wraparound arithmetic, INT32 output. */
        RANGE_INT32(DataType.INT32),
        /** ARITHMETIC_SEQUENCE: exact integer wraparound arithmetic, INT64 output. */
        RANGE_INT64(DataType.INT64),
        /** Floating tArgs must be cast to integer storage before arithmetic. */
        RANGE_INT32_OFFSET_SINGLE_OP(DataType.INT32),
        /** A descending range must retain its negative delta. */
        RANGE_INT64_REVERSE(DataType.INT64),
        /** ARITHMETIC_SEQUENCE: direct-T multiply-then-add (no FMA contraction), FLOAT32. */
        RANGE_FLOAT(DataType.FLOAT),
        /** ARITHMETIC_SEQUENCE: HALF's own three-rounding formula (index cast, widen-multiply-narrow, widen-add-narrow). */
        RANGE_HALF(DataType.HALF),
        /** LINSPACE_LERP: {@code start + step*e} computed entirely in double, single truncating cast at the end. */
        LINSPACE_FLOAT(DataType.FLOAT),
        /** DOUBLE endpoint metadata is not a DOUBLE MLX tensor operand. */
        LINSPACE_FLOAT_SINGLE_OP(DataType.FLOAT),
        /** EYE: plain (no batch dims). */
        EYE_PLAIN(DataType.FLOAT),
        /** EYE: batched -- plane broadcast across a leading batch dimension. */
        EYE_BATCH(DataType.FLOAT),
        /** FILL (fixed body, {@code metaConstantGenFillValue}): ones_as. */
        ONES_AS(DataType.FLOAT),
        /** FILL (fixed body, {@code metaConstantGenFillValue}): zeros_as. */
        ZEROS_AS(DataType.FLOAT),
        /** FILL (reads the slot's own bArg(0), {@code metaConstantGenReadsInitBArg0}): create(init=true). */
        CREATE_INIT_TRUE(DataType.FLOAT),
        /** Shape-metadata family, SHAPE_OF: a short compile-time-known vector, D-arg dtype override. */
        SHAPE_OF_D_ARG(DataType.INT32),
        /** Shape-metadata family, RANK_OF: a single compile-time-known scalar, D-arg dtype override. */
        RANK_D_ARG(DataType.INT32),
        /** Shape-metadata family, SIZE_OF: a single compile-time-known scalar, D-arg dtype override. */
        SIZE_D_ARG(DataType.INT32),
        /** Shape-metadata family, SIZE_AT_OF: a single compile-time-known scalar, D-arg dtype override. */
        SIZE_AT_D_ARG(DataType.INT32),
        // Exact storage and shape-only source regression cases:
        RANGE_DOUBLE(DataType.DOUBLE),
        RANGE_BFLOAT16(DataType.BFLOAT16),
        LINSPACE_TYPED_FLOAT(DataType.FLOAT),
        LINSPACE_TYPED_DOUBLE(DataType.DOUBLE),
        LINSPACE_TYPED_HALF(DataType.HALF),
        LINSPACE_TYPED_BFLOAT16(DataType.BFLOAT16),
        LINSPACE_TYPED_INT8(DataType.INT8),
        LINSPACE_TYPED_INT16(DataType.INT16),
        LINSPACE_TYPED_INT32(DataType.INT32),
        LINSPACE_TYPED_INT64(DataType.INT64),
        LINSPACE_TYPED_UINT8(DataType.UINT8),
        LINSPACE_TYPED_UINT16(DataType.UINT16),
        LINSPACE_TYPED_UINT32(DataType.UINT32),
        LINSPACE_TYPED_UINT64(DataType.UINT64),
        LINSPACE_SINGLETON_NEGATIVE_ZERO(DataType.DOUBLE),
        LINSPACE_SINGLETON_INFINITY_STEP(DataType.DOUBLE),
        EYE_DOUBLE(DataType.DOUBLE),
        ONES_AS_DOUBLE(DataType.DOUBLE),
        ZEROS_AS_DOUBLE(DataType.DOUBLE),
        CREATE_INIT_TRUE_DOUBLE(DataType.DOUBLE),
        SET_SCALAR_FLOAT(DataType.FLOAT),
        SET_SCALAR_DOUBLE(DataType.DOUBLE);

        final DataType outputType;

        Case(DataType outputType) {
            this.outputType = outputType;
        }
    }

    private static final long[] PROBE_SHAPE = {4, 4};
    private static final long[] SHAPE = {4, 6};

    private boolean previousHelpers;
    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    /**
     * Every branch below produces the raw constant-generation result then chains one
     * trailing {@code reshape} (a SHAPE_MANIPULATION row MLX already lowers,
     * {@code mlxStructuralKey}'s {@code "reshape"} entry) that prepends a leading size-1
     * dimension. {@code GraphAnalysisUtils::profileSegment}'s {@code totalOps} is the raw
     * slot count of the candidate segment, and {@code MlxIRBuilder::analyzeSegment}
     * accepts an explicitly pinned one-slot segment; the SINGLE_OP cases exercise that.
     * The other cases also cover a generator composed with a structural row --
     * CpuConstantGenerationProgram.h's own doc comment confirms CONSTANT_GENERATION rows
     * are specifically designed to coexist with other rows in a multi-row segment, so
     * this reshape is the representative way to exercise that. The
     * reshape only changes shape metadata, never a value, so bit-exactness of the
     * generator's own output is still exactly what {@link #mlxLowersConstantGeneration}
     * checks.
     */
    private static SameDiff graphFor(Case c) {
        SameDiff sd = SameDiff.create();
        switch (c) {
            case RANGE_DOUBLE:
            case RANGE_BFLOAT16:
                sd.range(-0.1, 0.9, 0.1, c.outputType).rename("out");
                break;
            case LINSPACE_TYPED_FLOAT:
            case LINSPACE_TYPED_DOUBLE:
            case LINSPACE_TYPED_HALF:
            case LINSPACE_TYPED_BFLOAT16:
            case LINSPACE_TYPED_INT8:
            case LINSPACE_TYPED_INT16:
            case LINSPACE_TYPED_INT32:
            case LINSPACE_TYPED_INT64:
            case LINSPACE_TYPED_UINT8:
            case LINSPACE_TYPED_UINT16:
            case LINSPACE_TYPED_UINT32:
            case LINSPACE_TYPED_UINT64: {
                SDVariable start = sd.constant(Nd4j.scalar(c.outputType, 1.0));
                SDVariable stop = sd.constant(Nd4j.scalar(c.outputType, 10.0));
                SDVariable count = sd.constant(Nd4j.scalar(DataType.INT64, 7));
                new Linspace(sd, start, stop, count, c.outputType).outputVariable().rename("out");
                break;
            }
            case LINSPACE_SINGLETON_NEGATIVE_ZERO:
            case LINSPACE_SINGLETON_INFINITY_STEP: {
                SDVariable start = sd.constant(Nd4j.scalar(DataType.DOUBLE, -0.0));
                double stopValue = c == Case.LINSPACE_SINGLETON_INFINITY_STEP ? Double.POSITIVE_INFINITY : 1.0;
                SDVariable stop = sd.constant(Nd4j.scalar(DataType.DOUBLE, stopValue));
                SDVariable count = sd.constant(Nd4j.scalar(DataType.INT64, 1));
                new Linspace(sd, start, stop, count, DataType.DOUBLE).outputVariable().rename("out");
                break;
            }
            case EYE_DOUBLE:
                sd.math().eye(3, 3, DataType.DOUBLE, 2).reshape(1, 2, 3, 3).rename("out");
                break;
            case ONES_AS_DOUBLE: {
                SDVariable x = sd.placeHolder("x", DataType.DOUBLE, SHAPE);
                sd.onesLike(x).reshape(1, SHAPE[0], SHAPE[1]).rename("out");
                break;
            }
            case ZEROS_AS_DOUBLE: {
                SDVariable x = sd.placeHolder("x", DataType.DOUBLE, SHAPE);
                sd.zerosLike(x).reshape(1, SHAPE[0], SHAPE[1]).rename("out");
                break;
            }
            case CREATE_INIT_TRUE_DOUBLE: {
                SDVariable shapeConst = sd.constant(Nd4j.createFromArray(new long[]{SHAPE[0], SHAPE[1]}));
                sd.create(shapeConst, DataType.DOUBLE, "c", true).reshape(1, SHAPE[0], SHAPE[1]).rename("out");
                break;
            }
            case SET_SCALAR_FLOAT:
            case SET_SCALAR_DOUBLE: {
                SDVariable x = sd.placeHolder("x", c.outputType, SHAPE);
                x.assign(-0.0).reshape(1, SHAPE[0], SHAPE[1]).rename("out");
                break;
            }
            case RANGE_INT32:
                sd.range(0.0, 10.0, 2.0, DataType.INT32).reshape(1, 5).rename("out");
                break;
            case RANGE_INT64:
                sd.range(0.0, 12.0, 3.0, DataType.INT64).reshape(1, 4).rename("out");
                break;
            case RANGE_INT32_OFFSET_SINGLE_OP:
                sd.range(1.5, 10.0, 2.5, DataType.INT32).rename("out");
                break;
            case RANGE_INT64_REVERSE:
                sd.range(12.0, 0.0, -3.0, DataType.INT64).reshape(1, 4).rename("out");
                break;
            case RANGE_FLOAT:
                sd.range(0.0, 1.0, 0.1, DataType.FLOAT).reshape(1, 10).rename("out");
                break;
            case RANGE_HALF:
                sd.range(0.0, 1.0, 0.1, DataType.HALF).reshape(1, 10).rename("out");
                break;
            case LINSPACE_FLOAT:
                sd.linspace(DataType.FLOAT, 1.0, 10.0, 7).reshape(1, 7).rename("out");
                break;
            case LINSPACE_FLOAT_SINGLE_OP:
                sd.linspace(DataType.FLOAT, -1.0, 2.0, 7).rename("out");
                break;
            case EYE_PLAIN:
                sd.math().eye(4, 4, DataType.FLOAT).reshape(1, 4, 4).rename("out");
                break;
            case EYE_BATCH:
                sd.math().eye(3, 3, DataType.FLOAT, 2).reshape(1, 2, 3, 3).rename("out");
                break;
            case ONES_AS: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                sd.onesLike(x).reshape(1, SHAPE[0], SHAPE[1]).rename("out");
                break;
            }
            case ZEROS_AS: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                sd.zerosLike(x).reshape(1, SHAPE[0], SHAPE[1]).rename("out");
                break;
            }
            case CREATE_INIT_TRUE: {
                SDVariable shapeConst = sd.constant(Nd4j.createFromArray(new long[]{SHAPE[0], SHAPE[1]}));
                sd.create(shapeConst, DataType.FLOAT, "c", true).reshape(1, SHAPE[0], SHAPE[1]).rename("out");
                break;
            }
            case SHAPE_OF_D_ARG: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                Shape op = new Shape(sd, x);
                op.addDArgument(DataType.INT32);
                op.outputVariable().reshape(1, SHAPE.length).rename("out");
                break;
            }
            case RANK_D_ARG: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                Rank op = new Rank(sd, x);
                op.addDArgument(DataType.INT32);
                op.outputVariable().reshape(1).rename("out");
                break;
            }
            case SIZE_D_ARG: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                Size op = new Size(sd, x);
                op.addDArgument(DataType.INT32);
                op.outputVariable().reshape(1).rename("out");
                break;
            }
            case SIZE_AT_D_ARG: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
                SizeAt op = new SizeAt(sd, x, 1);
                op.addDArgument(DataType.INT32);
                op.outputVariable().reshape(1).rename("out");
                break;
            }
            default:
                throw new IllegalArgumentException("unhandled case " + c);
        }
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> inputsFor(Case c, long seed) {
        Nd4j.getRandom().setSeed(seed);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        switch (c) {
            case ONES_AS_DOUBLE:
            case ZEROS_AS_DOUBLE:
            case SET_SCALAR_FLOAT:
            case SET_SCALAR_DOUBLE:
                inputs.put("x", Nd4j.valueArrayOf(SHAPE, Double.NaN, c.outputType).dup('f'));
                break;
            case ONES_AS:
            case ZEROS_AS:
            case SHAPE_OF_D_ARG:
            case RANK_D_ARG:
            case SIZE_D_ARG:
            case SIZE_AT_D_ARG:
                inputs.put("x", Nd4j.rand(DataType.FLOAT, SHAPE).subi(0.5));
                break;
            default:
                // Pure generators (range/linspace/eye/create) read no placeholder.
                break;
        }
        return inputs;
    }

    private static INDArray eager(Case c, Map<String, INDArray> inputs) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = graphFor(c)) {
            return sd.output(inputs, "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static boolean isFloatFamily(DataType dt) {
        return dt == DataType.FLOAT || dt == DataType.HALF || dt == DataType.DOUBLE || dt == DataType.BFLOAT16;
    }

    /** Raw IEEE-754 bit pattern after a lossless widen to float32 (exact for FLOAT/HALF/BFLOAT16). */
    private static int[] floatBits(INDArray array) {
        float[] values = array.dup().data().asFloat();
        int[] out = new int[values.length];
        for (int i = 0; i < values.length; i++) out[i] = Float.floatToRawIntBits(values[i]);
        return out;
    }

    private static long[] doubleBits(INDArray array) {
        double[] values = array.dup().data().asDouble();
        long[] out = new long[values.length];
        for (int i = 0; i < values.length; i++) out[i] = Double.doubleToRawLongBits(values[i]);
        return out;
    }

    /** Exact integer comparison -- no rounding involved for any admitted integer dtype. */
    private static long[] intBits(INDArray array) {
        return array.dup().data().asLong();
    }

    /**
     * Whether the MLX lane is compiled into this binary and reports available for a plain
     * contiguous element-wise add, independent of this test's specific op families. Mirrors
     * {@link MlxElementwiseReduceNormLaneTest#laneAvailableOnThisHost}.
     */
    private static boolean laneAvailableOnThisHost() {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, PROBE_SHAPE);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, PROBE_SHAPE);
            x.add(y).rename("out");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> probeInputs = new LinkedHashMap<>();
            probeInputs.put("x", Nd4j.rand(DataType.FLOAT, PROBE_SHAPE));
            probeInputs.put("y", Nd4j.rand(DataType.FLOAT, PROBE_SHAPE));
            sd.output(probeInputs, "out");
            DspHandle handle = sd.dsp();
            if (!handle.isCompiled()) return false;
            handle.setBackendPriority(MLX);
            return handle.availableBackends().contains(MLX);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Case.class)
    void mlxLowersConstantGeneration(Case c) {
        assumeTrue(laneAvailableOnThisHost(),
                MLX + " is not built into this binary/host; nothing to test here");

        Map<String, INDArray> inputs = inputsFor(c, 777);
        INDArray expected = eager(c, inputs);

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graphFor(c)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(inputs, "out");

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, MLX + " " + c + " warm-up");
            DspPlanCompilation.requireSegmentBackend(handle, MLX);

            // Constant-generation ops are zero-input: the compiler can split the generation
            // op and its "out" rename/identity into separate segments. Pinning and proving
            // only segment 0 would let a trivial identity segment satisfy the assertion
            // while the real generation op silently resolves to whatever AUTO's own default
            // candidate is (OpenVINO on CPU), validating the wrong backend. Loop over every
            // segment, mirroring CpuMlirConstantGenerationParityTest.
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLX);
                handle.invalidateSegmentCache(i);
            }

            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(inputs, "out").get("out"),
                    MLX + " " + c + " settle after override");

            assertArrayEquals(expected.shape(), actual.shape(), MLX + " " + c + ": output shape");
            assertEquals(expected.dataType(), actual.dataType(), MLX + " " + c + ": output dtype");
            if (c.name().startsWith("LINSPACE_TYPED_"))
                assertEquals(c.outputType, actual.dataType(), MLX + " " + c + ": typed endpoint output dtype");

            boolean mlxCompiled = false;
            StringBuilder segmentBackends = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                if (i > 0) segmentBackends.append(", ");
                segmentBackends.append("seg").append(i).append('=').append(backend);
                mlxCompiled |= backend != null && backend.contains(MLX);
            }
            assertTrue(mlxCompiled,
                    MLX + " " + c + ": no segment was compiled by " + MLX + " (" + segmentBackends + ")");
            if (expected.dataType() == DataType.DOUBLE) {
                assertArrayEquals(doubleBits(expected), doubleBits(actual),
                        MLX + " " + c + ": DOUBLE values differ at raw 64-bit precision");
            } else if (isFloatFamily(expected.dataType())) {
                assertArrayEquals(floatBits(expected), floatBits(actual),
                        MLX + " " + c + ": not bit-exact with helpers-off native. expected=" + expected
                                + " actual=" + actual);
            } else {
                assertArrayEquals(intBits(expected), intBits(actual),
                        MLX + " " + c + ": not bit-exact with helpers-off native. expected=" + expected
                                + " actual=" + actual);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(false);
        }
    }
}
