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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.MethodOrderer;
import org.junit.jupiter.api.Order;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestMethodOrder;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.Create;
import org.nd4j.linalg.api.ops.impl.shape.OnesAs;
import org.nd4j.linalg.api.ops.impl.shape.Rank;
import org.nd4j.linalg.api.ops.impl.shape.SequenceMask;
import org.nd4j.linalg.api.ops.impl.shape.Shape;
import org.nd4j.linalg.api.ops.impl.shape.Size;
import org.nd4j.linalg.api.ops.impl.shape.SizeAt;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Fill;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Bit-exact parity of the CPU-MLIR consumer of the shared kernelspec IOTA constant-generation
 * contracts ({@code graph/kernelspec/ConstantGenerationContract.h}'s {@code describeOneHotContract},
 * {@code describeEyeContract}, {@code describeSequenceMaskContract}, {@code describeLinspaceContract},
 * {@code describeShapeMetadataContract}, {@code describeDtypeLimitContract}) against the eager
 * native CPU ops, for every one of the nine {@code ConstantGenIotaKind} values this lane consumes:
 * {@code ONE_HOT}, {@code EYE}, {@code SEQUENCE_MASK}, {@code LINSPACE_LERP}, {@code RANK_OF},
 * {@code SIZE_OF}, {@code SIZE_AT_OF}, {@code SHAPE_OF}, {@code DTYPE_LIMIT} (the CPU half: the
 * central dispatcher, {@code kernelspec::emitDispatchRange}, emitting these rows through the
 * CPU-MLIR lane tables in {@code CpuKernelExprLane.cpp}).
 *
 * <p>Guards a real operand-resolution hazard in constant-generation emission:
 * re-deriving every contract as {@code describeXContract(&slot, 0, 1, outputs.data(),
 * outputs.size(), inputs.data(), inputs.size())} would treat the per-slot compacted operand vectors
 * ({@code outputs}/{@code inputs}, already-resolved {@code NDArray*} in wiring order, used only to
 * bind MLIR memrefs) as if they were the plan's own {@code outputSlots}/{@code externalInputs}
 * arrays -- the same arrays admission resolves operands through via
 * {@code slot.wiring.outputSlotIndices[o]}/{@code inputSourceIndices[i]} (negative = external/
 * constant) and {@code kernelspec::planSourceShapeInfo}. Passing a 1-or-2-element compacted vector
 * where the contract expects the full plan surface would silently resolve the wrong operand (or
 * none at all) for any row with more than one wired input or more than one total plan slot.
 * Instead, the emitter threads {@code slots}/{@code slotIdx}/{@code totalSlots}/
 * {@code outputSlots}/{@code totalOutputSlots}/{@code externalInputs}/{@code numExternalInputs}
 * through so admission and emission resolve every operand through the identical plan surface and
 * can never disagree about what a row needs.
 *
 * <p>Models {@link CpuMlirIntegerReductionParityTest}'s MLIR-CPU-JIT segment-override harness,
 * generalized to the nine IOTA kinds. "The lane ran" is tracked the same way
 * {@code RandomFamilyRawBitParityTest}'s {@code assertSegmentsCompiledByBackendSubstring} does, by
 * checking {@link DspHandle#segmentCompiledBackend(int)} directly.
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=CpuMlirConstantGenerationParityTest \
 *       -Dbackend.artifactId=nd4j-native \
 *       2&gt;&amp;1 | tee /tmp/cpu-constgen.log
 * </pre>
 */
@DisplayName("CPU-MLIR constant-generation IOTA contract lane parity")
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
class CpuMlirConstantGenerationParityTest {

    private static final String MLIR_CPU = "MLIR CPU JIT";

    /**
     * One entry per {@code ConstantGenIotaKind} this lane consumes, plus one entry per
     * {@code ConstantGenExpansion::FILL} row ({@code ones_as}, {@code create}, and the
     * literal {@code fill} op -- see {@link #onesAsIsBitExact}, {@link #createInitTrueIsBitExact},
     * {@link #fillIsBitExact}). {@code zeros_as} is deliberately NOT a {@code Kind} here: no Java
     * {@code DynamicCustomOp} subclass anywhere under {@code nd4j/} declares
     * {@code opName() == "zeros_as"} ({@code ZerosLike.opName()} is the unrelated
     * {@code "zeroslike"} op; {@code nd4j-op-def.pbtxt}'s {@code zeros_as} entry is import/op-
     * registration metadata, not a generated class) -- adding coverage for it would require a raw
     * {@code DynamicCustomOp.builder("zeros_as")} call, which this suite deliberately avoids.
     */
    enum Kind {
        ONE_HOT, EYE, SEQUENCE_MASK, LINSPACE, RANK, SIZE, SIZE_AT, SHAPE, MIN_MAX_DATATYPE,
        ONES_AS, CREATE, FILL
    }

    /** Kinds whose segment actually compiled through "MLIR CPU JIT" in at least one case. */
    private static final Set<Kind> LANE_RAN = ConcurrentHashMap.newKeySet();

    @FunctionalInterface
    private interface GraphFn {
        void build(SameDiff sd);
    }

    // ───────────────────────── shared harness ─────────────────────────

    /**
     * Eager, no-DSP reference with platform helpers disabled (ADR-0141's oracle contract): the
     * plain op-by-op native path, never a second DSP execution mode.
     */
    private static INDArray runReference(GraphFn fn, Map<String, INDArray> placeholders) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        env.allowHelpers(false);
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            fn.build(reference);
            reference.setOutputs("out");
            return reference.output(placeholders, "out").get("out").dup();
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Builds the same graph through DSP, warms it up (native fallback, no MLIR override installed
     * yet), then overrides every segment to "MLIR CPU JIT" and re-executes, recording {@code kind}
     * as lane-ran whenever any segment actually compiled through MLIR.
     */
    private static INDArray runMlirCompiled(GraphFn fn, Map<String, INDArray> placeholders, Kind kind,
            String context) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            fn.build(sd);
            sd.setOutputs("out");

            // Warm-up: routes through DSP's native fallback (no MLIR override installed yet),
            // compiling the plan so its segments can be overridden below.
            sd.output(placeholders, "out");
            overrideSegmentsToMlirCpu(sd, context);

            // The call right after override+invalidate only commits the warmup output and
            // defers the MLIR-compiled execution to the next call (DSP
            // one-application-per-invocation fix, NativeDynamicShapePlan_segments.cpp's
            // invocationSatisfiedByWarmup). DspPlanCompilation#executeUntilLaneExecuted is the
            // shared (bounded) settle loop that waits for real execution instead of accepting
            // the warmup-only commit.
            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                    () -> sd.output(placeholders, "out").get("out"), context);
            recordIfMlirCompiled(sd, kind);
            return actual;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void overrideSegmentsToMlirCpu(SameDiff sd, String context) {
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, context + " (warm-up before MLIR CPU JIT override)");
        DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
        for (int i = 0; i < handle.numSegments(); i++) {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
            handle.invalidateSegmentCache(i);
        }
    }

    /**
     * Only when the DSP handle shows "MLIR CPU JIT" actually compiled this case's segment does
     * {@code kind} count as lane-ran -- oneDNN/ACL or plain native fallback winning resolution is
     * not a lane failure in isolation, but {@link #everyConstantGenerationKindLaneRan} demands
     * every kind win at least once across its whole case catalog.
     */
    private static void recordIfMlirCompiled(SameDiff sd, Kind kind) {
        DspHandle handle = sd.dsp();
        if (handle == null || !handle.isCompiled()) return;
        for (int i = 0; i < handle.numSegments(); i++) {
            String backend = handle.segmentCompiledBackend(i);
            if (backend != null && backend.contains("MLIR")) {
                LANE_RAN.add(kind);
                return;
            }
        }
    }

    /**
     * Bit-exact comparison: raw IEEE bit pattern for floating dtypes (catches sign/NaN/rounding
     * differences a tolerance-based comparison would hide), exact integer/bool value otherwise.
     */
    private static void assertBitExact(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        DataType dt = expected.dataType();
        long n = expected.length();
        // A zero-length result (shape_of a scalar) carries no data buffer: dtype and shape are the whole value.
        if (n == 0) {
            assertTrue(actual.isEmpty(), context + ": expected an empty result");
            return;
        }
        if (dt == DataType.FLOAT || dt == DataType.HALF || dt == DataType.BFLOAT16) {
            for (long i = 0; i < n; i++) {
                int e = Float.floatToRawIntBits(expected.getFloat(i));
                int a = Float.floatToRawIntBits(actual.getFloat(i));
                assertEquals(e, a, context + ": float bits mismatch at flat index " + i + " expected="
                        + expected.getFloat(i) + " actual=" + actual.getFloat(i));
            }
        } else if (dt == DataType.DOUBLE) {
            for (long i = 0; i < n; i++) {
                long e = Double.doubleToRawLongBits(expected.getDouble(i));
                long a = Double.doubleToRawLongBits(actual.getDouble(i));
                assertEquals(e, a, context + ": double bits mismatch at flat index " + i + " expected="
                        + expected.getDouble(i) + " actual=" + actual.getDouble(i));
            }
        } else {
            long[] e = expected.dup().data().asLong();
            long[] a = actual.dup().data().asLong();
            assertArrayEquals(e, a, context + ": value mismatch. expected=" + Arrays.toString(e) + " actual="
                    + Arrays.toString(a));
        }
    }

    /** Widens {@code values} to LONG, then narrows with {@code castTo} -- the same raw-bit-pattern
     *  idiom {@link CpuMlirIntegerReductionParityTest#fromBits} uses, generalized to any source
     *  dtype this class needs built from a literal array. */
    private static INDArray fromLongs(DataType dt, long[] values) {
        INDArray flat = Nd4j.createFromArray(values.clone());
        try {
            return dt == DataType.LONG ? flat.dup() : flat.castTo(dt);
        } finally {
            flat.close();
        }
    }

    private static INDArray zerosOfShape(DataType dt, long[] shape) {
        return shape.length == 0 ? Nd4j.scalar(dt, 0.0) : Nd4j.zeros(dt, shape);
    }

    @Test
    @Order(2)
    void everyConstantGenerationKindLaneRan() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        EnumSet<Kind> missing = EnumSet.allOf(Kind.class);
        missing.removeAll(LANE_RAN);
        assertTrue(missing.isEmpty(),
                "constant-generation kinds whose segment never compiled through MLIR CPU JIT in any case: "
                        + missing + " -- either MlirCpuGraphBackend never resolved on this build, or those "
                        + "CONSTANT_GENERATION rows declined.");
    }

    // ───────────────────────── ONE_HOT ─────────────────────────

    private static final DataType[] ONE_HOT_INDEX_DTYPES = {
            DataType.INT32, DataType.INT64, DataType.FLOAT, DataType.DOUBLE
    };
    private static final DataType[] ONE_HOT_OUTPUT_DTYPES = {
            DataType.FLOAT, DataType.HALF, DataType.INT32, DataType.INT64
    };
    private static final int ONE_HOT_DEPTH = 4;
    private static final double ONE_HOT_ON = 5.0;
    private static final double ONE_HOT_OFF = -2.0;
    /** In-range (0,2,3,1), negative (-1) and out-of-range (>= depth, 10) indices in one sweep. */
    private static final long[] ONE_HOT_INDICES = {0L, 2L, -1L, 10L, 3L, 1L};

    static final class OneHotCase {
        final DataType indicesDtype;
        final int axis;
        final DataType outputDtype;

        OneHotCase(DataType indicesDtype, int axis, DataType outputDtype) {
            this.indicesDtype = indicesDtype;
            this.axis = axis;
            this.outputDtype = outputDtype;
        }

        @Override
        public String toString() {
            return "oneHot_indices" + indicesDtype + "_axis" + axis + "_out" + outputDtype;
        }
    }

    static Stream<OneHotCase> oneHotCases() {
        List<OneHotCase> cases = new ArrayList<>();
        for (DataType idxDt : ONE_HOT_INDEX_DTYPES) {
            for (int axis : new int[] {-1, 0}) {
                for (DataType outDt : ONE_HOT_OUTPUT_DTYPES) {
                    cases.add(new OneHotCase(idxDt, axis, outDt));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("oneHotCases")
    @Order(1)
    void oneHotIsBitExact(OneHotCase c) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        INDArray indices = fromLongs(c.indicesDtype, ONE_HOT_INDICES);
        try {
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("indices", indices);
            GraphFn fn = sd -> {
                SDVariable x = sd.placeHolder("indices", c.indicesDtype, indices.shape());
                sd.oneHot("out", x, ONE_HOT_DEPTH, c.axis, ONE_HOT_ON, ONE_HOT_OFF, c.outputDtype);
            };

            INDArray expected = runReference(fn, placeholders);
            try {
                INDArray actual = runMlirCompiled(fn, placeholders, Kind.ONE_HOT, c.toString());
                assertBitExact(expected, actual, c.toString());
            } finally {
                expected.close();
            }
        } finally {
            indices.close();
        }
    }

    // ───────────────────────── EYE ─────────────────────────

    private static final DataType[] EYE_DTYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.INT32, DataType.INT64
    };

    static final class EyeCase {
        final String scenario;
        final int rows;
        final int cols;
        final long[] batchDims;
        final DataType dtype;

        EyeCase(String scenario, int rows, int cols, long[] batchDims, DataType dtype) {
            this.scenario = scenario;
            this.rows = rows;
            this.cols = cols;
            this.batchDims = batchDims;
            this.dtype = dtype;
        }

        @Override
        public String toString() {
            return "eye_" + scenario + "_r" + rows + "_c" + cols + "_batch" + Arrays.toString(batchDims)
                    + "_" + dtype;
        }
    }

    static Stream<EyeCase> eyeCases() {
        List<EyeCase> cases = new ArrayList<>();
        for (DataType dt : EYE_DTYPES) {
            cases.add(new EyeCase("square", 4, 4, new long[0], dt));
            cases.add(new EyeCase("rectTall", 5, 3, new long[0], dt));
            cases.add(new EyeCase("rectWide", 3, 5, new long[0], dt));
            cases.add(new EyeCase("batch1d", 2, 3, new long[] {2}, dt));
            cases.add(new EyeCase("batch2d", 2, 2, new long[] {2, 2}, dt));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("eyeCases")
    @Order(1)
    void eyeIsBitExact(EyeCase c) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        Map<String, INDArray> placeholders = new HashMap<>();
        GraphFn fn = sd -> sd.math().eye("out", c.rows, c.cols, c.dtype, c.batchDims);

        INDArray expected = runReference(fn, placeholders);
        try {
            INDArray actual = runMlirCompiled(fn, placeholders, Kind.EYE, c.toString());
            assertBitExact(expected, actual, c.toString());
        } finally {
            expected.close();
        }
    }

    // ───────────────────────── SEQUENCE_MASK ─────────────────────────

    private static final long[] SEQ_LENGTHS = {3, 1, 4, 0, 2};
    private static final DataType[] SEQ_LENGTHS_DTYPES = {DataType.INT32, DataType.INT64};
    private static final DataType[] SEQ_OUTPUT_DTYPES = {
            DataType.BOOL, DataType.FLOAT, DataType.INT32, DataType.INT64
    };

    static final class SeqMaskCase {
        final DataType lengthsDtype;
        final int maxLen;
        final DataType outputDtype;

        SeqMaskCase(DataType lengthsDtype, int maxLen, DataType outputDtype) {
            this.lengthsDtype = lengthsDtype;
            this.maxLen = maxLen;
            this.outputDtype = outputDtype;
        }

        @Override
        public String toString() {
            return "sequenceMask_lengths" + lengthsDtype + "_maxLen" + maxLen + "_out" + outputDtype;
        }
    }

    static Stream<SeqMaskCase> sequenceMaskCases() {
        List<SeqMaskCase> cases = new ArrayList<>();
        for (DataType lenDt : SEQ_LENGTHS_DTYPES) {
            // maxLen=5 covers every length (no truncation); maxLen=3 truncates the length-4 row.
            for (int maxLen : new int[] {5, 3}) {
                for (DataType outDt : SEQ_OUTPUT_DTYPES) {
                    cases.add(new SeqMaskCase(lenDt, maxLen, outDt));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "sequenceMaskExplicitWidthTruncates_{0}")
    @MethodSource("wideLengthsDtypes")
    @Order(1)
    void sequenceMaskExplicitWidthTruncates(DataType lengthsDtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "native CPU regression");
        long[] values = lengthsDtype == DataType.INT64
                ? new long[] {3, -1, 4, 0, 5_000_000_000L}
                : new long[] {3, 1, 4, 0, 5_000_000_000L};
        try (INDArray lengths = fromLongs(lengthsDtype, values)) {
            for (int width : new int[] {0, 2, 6}) {
                try (INDArray maxlen = Nd4j.scalar(DataType.INT64, width);
                     INDArray scalarMax = Nd4j.exec(new SequenceMask(lengths, width, DataType.INT32))[0];
                     INDArray tensorMax = Nd4j.exec(new SequenceMask(lengths, maxlen, DataType.INT32))[0]) {
                    assertArrayEquals(new long[] {values.length, width}, scalarMax.shape());
                    assertArrayEquals(new long[] {values.length, width}, tensorMax.shape());
                    assertBitExact(scalarMax, tensorMax, "explicit maxlen " + width);
                    for (int row = 0; row < values.length; ++row) {
                        for (int column = 0; column < width; ++column) {
                            assertEquals(column < values[row] ? 1 : 0, scalarMax.getInt(row, column),
                                    "lengths=" + lengthsDtype + " width=" + width + " row=" + row);
                        }
                    }
                }
            }
        }
    }

    static Stream<DataType> wideLengthsDtypes() {
        return Stream.of(DataType.INT64, DataType.UINT64);
    }

    /**
     * A runtime INT64/UINT64 lengths tensor is legal for sequence_mask, and CPU MLIR compares in
     * full 64 bits, so the shared SequenceMaskContract must not decline it -- only OpenVINO's
     * 32-bit compare does, in its own admission. Lengths past int32 (and a negative signed length)
     * must stay bit-exact, and the segment must actually compile through MLIR CPU JIT.
     */
    @ParameterizedTest(name = "sequenceMaskWideRuntimeLengthsCompile_{0}")
    @MethodSource("wideLengthsDtypes")
    @Order(1)
    void sequenceMaskWideRuntimeLengthsCompile(DataType lengthsDtype) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        long[] values = lengthsDtype == DataType.INT64
                ? new long[] {3, -1, 4, 0, 5_000_000_000L}
                : new long[] {3, 1, 4, 0, 5_000_000_000L};
        INDArray lengths = fromLongs(lengthsDtype, values);
        String context = "sequenceMaskWideRuntimeLengths_" + lengthsDtype;
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("lengths", lengths);
            GraphFn fn = sd -> {
                SDVariable l = sd.placeHolder("lengths", lengthsDtype, lengths.shape());
                sd.sequenceMask("out", l, 6, DataType.INT32);
            };
            INDArray expected = runReference(fn, placeholders);
            assertArrayEquals(new long[] {values.length, 6}, expected.shape(), context + ": explicit width");
            try (SameDiff sd = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                fn.build(sd);
                sd.setOutputs("out");
                sd.output(placeholders, "out");
                overrideSegmentsToMlirCpu(sd, context);
                INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                        () -> sd.output(placeholders, "out").get("out"), context);
                assertBitExact(expected, actual, context);
                DspHandle handle = sd.dsp();
                boolean mlirCompiled = false;
                for (int i = 0; i < handle.numSegments(); i++) {
                    String backend = handle.segmentCompiledBackend(i);
                    mlirCompiled |= backend != null && backend.contains("MLIR");
                }
                assertTrue(mlirCompiled, context
                        + ": wide runtime lengths must compile through MLIR CPU JIT, not decline to native");
            } finally {
                expected.close();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            lengths.close();
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("sequenceMaskCases")
    @Order(1)
    void sequenceMaskIsBitExact(SeqMaskCase c) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        INDArray lengths = fromLongs(c.lengthsDtype, SEQ_LENGTHS);
        try {
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("lengths", lengths);
            GraphFn fn = sd -> {
                SDVariable l = sd.placeHolder("lengths", c.lengthsDtype, lengths.shape());
                sd.sequenceMask("out", l, c.maxLen, c.outputDtype);
            };

            INDArray expected = runReference(fn, placeholders);
            try {
                INDArray actual = runMlirCompiled(fn, placeholders, Kind.SEQUENCE_MASK, c.toString());
                assertBitExact(expected, actual, c.toString());
            } finally {
                expected.close();
            }
        } finally {
            lengths.close();
        }
    }

    // ───────────────────────── LINSPACE_LERP ─────────────────────────

    private static final DataType[] LINSPACE_DTYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF};

    static final class LinspaceCase {
        final String scenario;
        final double start;
        final double stop;
        final long num;
        final DataType dtype;

        LinspaceCase(String scenario, double start, double stop, long num, DataType dtype) {
            this.scenario = scenario;
            this.start = start;
            this.stop = stop;
            this.num = num;
            this.dtype = dtype;
        }

        @Override
        public String toString() {
            return "linspace_" + scenario + "_" + dtype + "_start" + start + "_stop" + stop + "_num" + num;
        }
    }

    static Stream<LinspaceCase> linspaceCases() {
        List<LinspaceCase> cases = new ArrayList<>();
        for (DataType dt : LINSPACE_DTYPES) {
            cases.add(new LinspaceCase("singleElement", 5.0, 5.0, 1, dt));
            cases.add(new LinspaceCase("ascending", 2.0, 10.0, 5, dt));
            cases.add(new LinspaceCase("descending", 10.0, 2.0, 5, dt));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("linspaceCases")
    @Order(1)
    void linspaceIsBitExact(LinspaceCase c) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        Map<String, INDArray> placeholders = new HashMap<>();
        GraphFn fn = sd -> sd.linspace("out", c.dtype, c.start, c.stop, c.num);

        INDArray expected = runReference(fn, placeholders);
        try {
            INDArray actual = runMlirCompiled(fn, placeholders, Kind.LINSPACE, c.toString());
            assertBitExact(expected, actual, c.toString());
        } finally {
            expected.close();
        }
    }

    // ───────────────────── RANK_OF / SIZE_OF / SIZE_AT_OF / SHAPE_OF ─────────────────────

    private static final long[][] META_SHAPES = {{}, {7}, {3, 4}, {2, 3, 4}};
    /** {@code null} means the default-dtype path: no {@code addDArgument} call, native default
     *  (INT64, surfaced through the Java side as {@code DataType.LONG}) applies. */
    private static final DataType[] META_DTYPES = {DataType.INT32, DataType.INT64, DataType.UINT32, null};

    static final class ShapeMetaCase {
        final Kind kind;
        final long[] shape;
        final int dim;
        final DataType outputDtype;

        ShapeMetaCase(Kind kind, long[] shape, int dim, DataType outputDtype) {
            this.kind = kind;
            this.shape = shape;
            this.dim = dim;
            this.outputDtype = outputDtype;
        }

        @Override
        public String toString() {
            return kind + "_shape" + Arrays.toString(shape) + (kind == Kind.SIZE_AT ? "_dim" + dim : "")
                    + "_out" + outputDtype;
        }
    }

    private static SDVariable buildShapeMetaOp(SameDiff sd, Kind kind, SDVariable x, int dim,
            DataType outputDtype) {
        DynamicCustomOp op;
        switch (kind) {
            case RANK: op = new Rank(sd, x); break;
            case SIZE: op = new Size(sd, x); break;
            case SIZE_AT: op = new SizeAt(sd, x, dim); break;
            case SHAPE: op = new Shape(sd, x); break;
            default: throw new IllegalStateException("unhandled shape-metadata kind " + kind);
        }
        if (outputDtype != null) {
            op.addDArgument(outputDtype);
        }
        return sd.updateVariableNameAndReference(op.outputVariable(), "out");
    }

    static Stream<ShapeMetaCase> rankCases() {
        List<ShapeMetaCase> cases = new ArrayList<>();
        for (long[] shape : META_SHAPES) {
            for (DataType dt : META_DTYPES) {
                cases.add(new ShapeMetaCase(Kind.RANK, shape, 0, dt));
            }
        }
        return cases.stream();
    }

    static Stream<ShapeMetaCase> sizeCases() {
        List<ShapeMetaCase> cases = new ArrayList<>();
        for (long[] shape : META_SHAPES) {
            for (DataType dt : META_DTYPES) {
                cases.add(new ShapeMetaCase(Kind.SIZE, shape, 0, dt));
            }
        }
        return cases.stream();
    }

    static Stream<ShapeMetaCase> shapeOfCases() {
        List<ShapeMetaCase> cases = new ArrayList<>();
        for (long[] shape : META_SHAPES) {
            for (DataType dt : META_DTYPES) {
                cases.add(new ShapeMetaCase(Kind.SHAPE, shape, 0, dt));
            }
        }
        return cases.stream();
    }

    static Stream<ShapeMetaCase> sizeAtCases() {
        List<ShapeMetaCase> cases = new ArrayList<>();
        for (int dim : new int[] {0, -1}) {
            for (DataType dt : META_DTYPES) {
                cases.add(new ShapeMetaCase(Kind.SIZE_AT, new long[] {5}, dim, dt));
            }
        }
        for (int dim : new int[] {0, 1, -1}) {
            for (DataType dt : META_DTYPES) {
                cases.add(new ShapeMetaCase(Kind.SIZE_AT, new long[] {2, 3, 4}, dim, dt));
            }
        }
        return cases.stream();
    }

    private void shapeMetaIsBitExact(ShapeMetaCase c) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        INDArray input = zerosOfShape(DataType.FLOAT, c.shape);
        try {
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", input);
            GraphFn fn = sd -> {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, c.shape);
                buildShapeMetaOp(sd, c.kind, x, c.dim, c.outputDtype);
            };

            INDArray expected = runReference(fn, placeholders);
            try {
                INDArray actual = runMlirCompiled(fn, placeholders, c.kind, c.toString());
                assertBitExact(expected, actual, c.toString());
            } finally {
                expected.close();
            }
        } finally {
            input.close();
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("rankCases")
    @Order(1)
    void rankIsBitExact(ShapeMetaCase c) {
        shapeMetaIsBitExact(c);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("sizeCases")
    @Order(1)
    void sizeIsBitExact(ShapeMetaCase c) {
        shapeMetaIsBitExact(c);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("sizeAtCases")
    @Order(1)
    void sizeAtIsBitExact(ShapeMetaCase c) {
        shapeMetaIsBitExact(c);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("shapeOfCases")
    @Order(1)
    void shapeOfIsBitExact(ShapeMetaCase c) {
        shapeMetaIsBitExact(c);
    }

    // ───────────────────────── DTYPE_LIMIT (min_max_datatype) ─────────────────────────

    private static final DataType[] MIN_MAX_DTYPES = {
            DataType.BOOL,
            DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
            DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64,
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16
    };

    static final class MinMaxCase {
        final DataType dtype;
        /** 0 = min, 1 = max (matches {@code MinMaxDataType}'s own iArgs[1] convention). */
        final int minOrMax;

        MinMaxCase(DataType dtype, int minOrMax) {
            this.dtype = dtype;
            this.minOrMax = minOrMax;
        }

        @Override
        public String toString() {
            return "minMaxDatatype_" + dtype + (minOrMax == 0 ? "_min" : "_max");
        }
    }

    static Stream<MinMaxCase> minMaxCases() {
        List<MinMaxCase> cases = new ArrayList<>();
        for (DataType dt : MIN_MAX_DTYPES) {
            cases.add(new MinMaxCase(dt, 0));
            cases.add(new MinMaxCase(dt, 1));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("minMaxCases")
    @Order(1)
    void minMaxDatatypeIsBitExact(MinMaxCase c) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        Map<String, INDArray> placeholders = new HashMap<>();
        GraphFn fn = sd -> sd.minMax("out", c.dtype.toInt(), c.minOrMax);

        INDArray expected = runReference(fn, placeholders);
        try {
            INDArray actual = runMlirCompiled(fn, placeholders, Kind.MIN_MAX_DATATYPE, c.toString());
            assertBitExact(expected, actual, c.toString());
        } finally {
            expected.close();
        }
    }

    // ───────────────────── FILL family: ones_as / create / fill ─────────────────────
    //
    // ConstantGenExpansion::FILL rows are a structurally different splat-to-shape family from the
    // nine IOTA kinds above: every destination element gets the SAME scalar (no per-coordinate
    // affine/comparison math), resolved via the shared kernelspec::FillContract / describeFillContract
    // (graph/kernelspec/ConstantGenerationContract.h). ones_as/zeros_as resolve a fixed CONST_F body
    // (metaConstantGenFillValue); create resolves its real fill value from its OWN slot's bArg(0)
    // ("init", default true -- metaConstantGenReadsInitBArg0), never from a tArg0 convention its
    // native IMPL (ops/declarable/generic/tensor/create.cpp) does not actually read.
    // create(init == false) leaves its native output genuinely undefined, so FillContract.
    // hasDefinedValue is false in that one case and every lane must decline rather than invent a
    // value -- see createInitFalseDeclinesMlir below. ones_as/create(init==true) always resolve
    // hasDefinedValue true.
    //
    // CAVEAT (flagged for reviewer sign-off, not silently assumed): the literal "fill" op below is
    // registered as a DATA_MOVEMENT/BROADCAST KernelSpec row, NOT a CONSTANT_GENERATION/FillContract
    // row -- unlike ones_as/zeros_as/create, it does not go through the central FillContract
    // dispatch (RowDispatchSelect.cpp's describeFillContract branch) at all, so its
    // bit-exact comparison here exercises whatever MLIR lane the DATA_MOVEMENT/BROADCAST category
    // uses, not the FillContract fix this file otherwise targets. It is included because the
    // dispatching instruction for this test named "fill" explicitly alongside ones_as/zeros_as/
    // create(init=true); fill_as (the actual FILL-contract sibling with no body and no init
    // convention) is NOT included here because G1's audit already established it always declines
    // (incompatible ABI), so it would never pass a positive bit-exact assertion. recordIfMlirCompiled
    // keys only on the "MLIR CPU JIT" backend-string substring, not on which category handled the
    // row, so Kind.FILL still correctly records whether SOME MLIR lane compiled this op; treat its
    // presence in everyConstantGenerationKindLaneRan as "broader MLIR coverage," not as proof that
    // "fill" itself routes through the CONSTANT_GENERATION contract.

    private static final DataType[] FILL_FAMILY_DTYPES = {
            DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE,
            DataType.INT32, DataType.INT64, DataType.BOOL
    };
    private static final long[] FILL_FAMILY_SHAPE = {3, 4};

    static Stream<DataType> fillFamilyDtypes() {
        return Arrays.stream(FILL_FAMILY_DTYPES);
    }

    // ───────────────────────── ones_as ─────────────────────────

    @ParameterizedTest(name = "onesAs_{0}")
    @MethodSource("fillFamilyDtypes")
    @Order(1)
    void onesAsIsBitExact(DataType dt) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        INDArray input = zerosOfShape(dt, FILL_FAMILY_SHAPE);
        try {
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", input);
            String context = "onesAs_" + dt;
            GraphFn fn = sd -> {
                SDVariable x = sd.placeHolder("x", dt, FILL_FAMILY_SHAPE);
                OnesAs op = new OnesAs(sd, x, dt);
                sd.updateVariableNameAndReference(op.outputVariable(), "out");
            };

            INDArray expected = runReference(fn, placeholders);
            try {
                INDArray actual = runMlirCompiled(fn, placeholders, Kind.ONES_AS, context);
                assertBitExact(expected, actual, context);
            } finally {
                expected.close();
            }
        } finally {
            input.close();
        }
    }

    // ───────────────────────── create(init = true) ─────────────────────────

    @ParameterizedTest(name = "createInitTrue_{0}")
    @MethodSource("fillFamilyDtypes")
    @Order(1)
    void createInitTrueIsBitExact(DataType dt) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        INDArray shapeValues = fromLongs(DataType.INT64, FILL_FAMILY_SHAPE);
        try {
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("shape", shapeValues);
            String context = "createInitTrue_" + dt;
            GraphFn fn = sd -> {
                SDVariable shapeVar = sd.placeHolder("shape", DataType.INT64, shapeValues.shape());
                Create op = new Create(sd, shapeVar, dt, "c", true);
                sd.updateVariableNameAndReference(op.outputVariable(), "out");
            };

            INDArray expected = runReference(fn, placeholders);
            try {
                INDArray actual = runMlirCompiled(fn, placeholders, Kind.CREATE, context);
                assertBitExact(expected, actual, context);
            } finally {
                expected.close();
            }
        } finally {
            shapeValues.close();
        }
    }

    // ───────────────────────── fill ─────────────────────────

    @ParameterizedTest(name = "fill_{0}")
    @MethodSource("fillFamilyDtypes")
    @Order(1)
    void fillIsBitExact(DataType dt) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        INDArray shapeValues = fromLongs(DataType.INT64, FILL_FAMILY_SHAPE);
        try {
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("shape", shapeValues);
            double fillValue = (dt == DataType.BOOL) ? 1.0 : 7.0;
            String context = "fill_" + dt;
            GraphFn fn = sd -> {
                SDVariable shapeVar = sd.placeHolder("shape", DataType.INT64, shapeValues.shape());
                Fill op = new Fill(sd, shapeVar, dt, fillValue);
                sd.updateVariableNameAndReference(op.outputVariable(), "out");
            };

            INDArray expected = runReference(fn, placeholders);
            try {
                INDArray actual = runMlirCompiled(fn, placeholders, Kind.FILL, context);
                assertBitExact(expected, actual, context);
            } finally {
                expected.close();
            }
        } finally {
            shapeValues.close();
        }
    }

    // ───────────────────────── create(init = false) must decline, not fabricate ─────────────────────────

    /**
     * {@code create(init == false)} leaves its native output genuinely undefined
     * ({@code ops/declarable/generic/tensor/create.cpp}'s {@code CUSTOM_OP_IMPL} only calls
     * {@code nullify()} when {@code init} is true), so {@code kernelspec::FillContract.
     * hasDefinedValue} must be {@code false} for this row. Per ADR-0141 (admission == build),
     * CPU-MLIR's admission is the central dispatcher's ({@code kernelspec::admitDispatchRange},
     * whose FillContract branch in {@code RowDispatchSelect.cpp} declines with
     * {@code "<row>: init=false leaves the output undefined"}), the same authority that plans the
     * build -- so it declines this row before AUTO resolution ever attempts a build, and before an
     * explicit "MLIR CPU JIT" pin is ever admitted. There is no
     * defined expected value to bit-compare against (the whole point is that none exists), so
     * this asserts the structural outcome instead: AUTO resolution never resolves this row to
     * MLIR, and an explicit override pin fails closed at
     * {@code BackendPlanManager#setSegmentBackendOverride} with the admission reason -- it must
     * never be admitted and fed to {@code DspPlanCompilation#executeUntilLaneExecuted} only to
     * throw later from a "rejected the concrete lowering" build failure.
     */
    @ParameterizedTest(name = "createInitFalseDeclinesMlir_{0}")
    @MethodSource("fillFamilyDtypes")
    @Order(1)
    void createInitFalseDeclinesMlir(DataType dt) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        INDArray shapeValues = fromLongs(DataType.INT64, FILL_FAMILY_SHAPE);
        try {
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("shape", shapeValues);
            String context = "createInitFalseDeclinesMlir_" + dt;
            final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
            try (SameDiff sd = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);

                SDVariable shapeVar = sd.placeHolder("shape", DataType.INT64, shapeValues.shape());
                Create op = new Create(sd, shapeVar, dt, "c", false);
                sd.updateVariableNameAndReference(op.outputVariable(), "out");
                sd.setOutputs("out");

                // AUTO resolution must decline MLIR for this row before ever attempting a build
                // (ADR-0141: admission == build). The output buffer is genuinely undefined here, so
                // this reads it only to drive AUTO resolution to a settled state, never to assert on
                // its contents.
                sd.output(placeholders, "out");
                DspHandle handle = sd.dsp();
                assertTrue(handle.numSegments() > 0, context + ": no DSP segment was compiled");
                for (int i = 0; i < handle.numSegments(); i++) {
                    String backend = handle.segmentCompiledBackend(i);
                    assertTrue(backend == null || !backend.contains("MLIR"),
                            context + ": AUTO resolution picked \"" + backend + "\" for segment " + i
                                    + " despite create(init == false) leaving its native output "
                                    + "genuinely undefined -- MLIR CPU JIT's pre-build admission must "
                                    + "decline this row the same way the deep build-time check does, "
                                    + "never waste a build attempt on it.");
                }

                // An explicit "MLIR CPU JIT" pin must fail closed at admission time with the exact
                // capability reason -- never silently succeed only to throw later from
                // DspPlanCompilation#executeUntilLaneExecuted's "rejected the concrete lowering" path.
                handle.setBackendPriority(MLIR_CPU);
                for (int i = 0; i < handle.numSegments(); i++) {
                    final int segment = i;
                    IllegalStateException declined = assertThrows(IllegalStateException.class,
                            () -> BackendPlanManager.setSegmentBackendOverride(
                                    handle.getNativePlanHandle(), segment, MLIR_CPU),
                            context + ": MLIR CPU JIT admitted segment " + i + ", which leaves "
                                    + "create(init == false)'s output genuinely undefined");
                    String message = String.valueOf(declined.getMessage());
                    assertTrue(message.contains("does not admit the segment")
                                    && message.contains("init=false leaves the output undefined"),
                            context + ": MLIR CPU JIT must decline segment " + i + " with its "
                                    + "admission reason: " + message);
                    assertFalse(message.contains("profitability floor"),
                            context + ": a pinned segment declined on profitability instead of "
                                    + "capability: " + message);
                }
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            }
        } finally {
            shapeValues.close();
        }
    }
}
