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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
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
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.shape.MergeAvg;
import org.nd4j.linalg.api.ops.impl.shape.MergeMax;
import org.nd4j.linalg.api.ops.impl.shape.MergeMaxIndex;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MergeAddOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * One dtype set per merge-family op, agreed by its declarable-op descriptor, its CPU helper, its
 * CUDA helper, and (for {@code mergemax}/{@code mergeadd}/{@code mergeavg}) its {@code KernelSpec}
 * row. Each set is proven directly: an eager native forward/backward run (helpers off, the same
 * {@link #nativeEagerExec} oracle contract {@code CrossMergeLaneParityTest} uses) for every dtype
 * the set contains, a DSP run per lane for a representative dtype (and, for {@code mergemax},
 * BOOL specifically) that is bit-exact and held to the lane's live {@code COVERAGE} verdict for
 * that (row, dtype) cell through {@link LaneUnderTest#assertCoverageContract} -- an admitted row
 * selects the lane and its in-lane output is re-checked, never assuming compilation from the mode
 * alone -- and a rejection test proving every dtype outside a set fails with a clean
 * {@code DeclarableOp::validateDataTypes} message ({@code "Op: [name]..."}) rather than reaching
 * the {@code BUILD_SINGLE_SELECTOR} unhandled-type branch.
 *
 * <p><b>The four sets:</b>
 * <ul>
 *   <li>{@code mergemax}/{@code mergemax_bp}: {@code SD_COMMON_TYPES} (BOOL + every float/int
 *       kind). Both native helpers (helpers/cpu/merge.cpp {@code mergeMax_}/{@code
 *       mergeMaxBp_}, helpers/cuda/merge.cu's) are {@code SD_COMMON_TYPES};
 *       {@code DECLARE_TYPES(mergemax)}/{@code (mergemax_bp)} (merge_max.cpp) state
 *       {@code {ALL_FLOATS, ALL_INTS, BOOL}}; the generated {@code mergeMax} front door takes
 *       {@code NDARRAY} (Math.kt) so it does not reject BOOL ahead of the descriptor. The
 *       {@code KernelSpec} row (KernelSpecOpTable.cpp) admits BOOL through a
 *       {@code builtinDescribedBoolSignature} variadic signature, a described (executable)
 *       signature -- the legacy {@code builtinBoolSignature} carries {@code bodyDescribes=false}
 *       and is always rejected by {@code admitKernelExpr}. {@code mergemax_bp} has no
 *       {@code KernelSpec} row.
 *   <li>{@code mergeadd}/{@code mergeadd_bp}: {@code SD_COMMON_TYPES} (every float/int kind and
 *       BOOL). Both helpers on both backends select over {@code SD_COMMON_TYPES} and
 *       {@code DECLARE_TYPES(mergeadd)}/{@code (mergeadd_bp)} (merge_add.cpp) state
 *       {@code {ALL_FLOATS, ALL_INTS, BOOL}}. A BOOL sum is C++'s: each operand promotes to int and
 *       the store's {@code != 0} makes the fold the logical OR; the gradient broadcasts unchanged.
 *       {@link #mergeAddBoolIsLogicalOr} and {@link #mergeAddBpBoolBroadcastsTheGradient} pin it.
 *   <li>{@code mergeavg}/{@code mergeavg_bp}: {@code SD_FLOAT_TYPES} (float kinds only).
 *       {@code mergeAvg_}/{@code mergeAvgBp_} on both backends are {@code SD_FLOAT_TYPES} and
 *       {@code DECLARE_TYPES(mergeavg)}/{@code (mergeavg_bp)} (merge_avg.cpp) state
 *       {@code {ALL_FLOATS}}. A mean -- and the broadcast {@code gradOut/N} that is its gradient --
 *       is never meaningfully integer or bool. {@link #mergeAvgRejectsIntCleanly},
 *       {@link #mergeAvgRejectsBoolCleanly}, {@link #mergeAvgBpRejectsIntCleanly} and
 *       {@link #mergeAvgBpRejectsBoolCleanly} guard the rejection.
 *   <li>{@code mergemaxindex}: {@code SD_NUMERIC_TYPES} input (helpers/cpu/merge.cpp
 *       {@code mergeMaxIndex_}, helpers/cuda/merge.cu's, both SD_NUMERIC_TYPES x
 *       SD_INDEXING_TYPES) x {@code SD_INDEXING_TYPES} output, matching
 *       {@code DECLARE_TYPES(mergemaxindex)} (merge_max_idx.cpp: {@code {ALL_INTS, ALL_FLOATS}}
 *       input, {@code {ALL_INDICES}} output). Included so the family's full dtype contract is
 *       exercised in one place.
 * </ul>
 *
 * <p>Follows {@code CrossMergeLaneParityTest}'s structure and helper idioms (same
 * {@link #nativeEagerExec}/{@link #assertBitExact} bodies, same {@link LaneUnderTest} usage). One
 * deliberate departure: every expected value is derived independently in Java from a closed-form
 * arithmetic fact about each op (sum/mean/max of a hand-built "ramp" -- see
 * {@link #buildRampOperands} -- or an explicit literal array for the BOOL cases), never from a
 * second native run, so correctness is checked against real arithmetic, not self-consistency.
 *
 * <p>{@code MergeMaxIndex(SameDiff, SDVariable[], DataType)} marks its {@code SameDiff} parameter
 * {@code @NonNull} (unlike the sibling {@code MergeMax}/{@code MergeAvg}/{@code MergeAddOp}
 * constructors), so graph builders here pass {@code vars[0].getSameDiff()}, never {@code null}.
 */
class MergeFamilyDtypeContractTest {

    /** The five lanes {@code mergemax}/{@code mergeadd}/{@code mergeavg}/{@code mergemaxindex}
     *  are in scope for in {@link LaneUnderTest}; same set {@code CrossMergeLaneParityTest}
     *  uses for this op family. */
    private static final LaneUnderTest[] LANES = {
            LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON, LaneUnderTest.NVRTC,
            LaneUnderTest.PTX, LaneUnderTest.VULKAN
    };

    private static final long[] SHAPE = {2, 2};
    private static final int SHAPE_LEN = 4;

    /** Spacing between positions in {@link #buildRampOperands}: large enough (10 > any {@link
     *  #ARITIES} entry minus one) that the winning operand at every position is always k =
     *  arity-1 regardless of position, and small enough that the largest value any formula in
     *  this class derives from it (mergeadd's sum, worst case 10*3*3 + 3 = 93) stays inside
     *  INT8's/UINT8's range -- the narrowest integer dtypes {@link #NUMERIC_DTYPES} contains. */
    private static final double SPACING = 10.0;

    private static final int[] ARITIES = {2, 3};

    /** mergemax/mergemax_bp's full admitted set (see class javadoc). BOOL can't carry a
     *  strictly-increasing ramp (only two values exist), so the generic ramp-formula matrix
     *  below uses {@link #NUMERIC_DTYPES} and BOOL gets its own dedicated golden tests
     *  ({@link #mergeMaxBoolWinnerIsLogicalOr}, {@link #mergeMaxBpBoolRoutesGradientByWinner},
     *  {@link #mergeMaxBoolLaneEmission}). */
    private static final DataType[] MERGEMAX_DTYPES = {
            DataType.BOOL, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE, DataType.HALF,
            DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
            DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64
    };

    /** mergeadd/mergeadd_bp's exact admitted set; also mergemax's/mergemaxindex's non-BOOL
     *  numeric domain (all three are SD_NUMERIC_TYPES on their native helpers) -- one array,
     *  reused by every ramp-formula matrix test below. */
    private static final DataType[] NUMERIC_DTYPES = {
            DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE, DataType.HALF,
            DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
            DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64
    };

    /** mergeavg/mergeavg_bp's exact admitted set (merge_avg.cpp's DECLARE_TYPES, now matched by
     *  both native helpers -- see class javadoc). */
    private static final DataType[] FLOAT_DTYPES = {
            DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE, DataType.HALF
    };

    // ==================================================================
    // Shared helpers (bodies match CrossMergeLaneParityTest's)
    // ==================================================================

    /** Native ground truth via a real eager execution with helpers disabled through a scoped
     *  {@link OpContext} (never the global {@code Nd4j.getEnvironment().allowHelpers(false)}
     *  toggle -- other tests running concurrently in this JVM must not observe it). */
    private static void nativeEagerExec(DynamicCustomOp op, INDArray... outputs) {
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(outputs);
            ctx.setIArguments(op.iArgs());
            ctx.setTArguments(op.tArgs());
            ctx.setBArguments(op.bArgs());
            Nd4j.exec(op, ctx);
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new RuntimeException("native eager execution failed", e);
        }
    }

    /** Values widened to the same host type and compared bit-for-bit (treating NaN == NaN, and
     *  distinguishing -0.0 from +0.0 via raw bits) -- bit-exact, not an approximate tolerance. */
    private static void assertBitExact(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype mismatch");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape mismatch");
        DataType dtype = expected.dataType();
        if (dtype == DataType.FLOAT || dtype == DataType.DOUBLE || dtype == DataType.HALF
                || dtype == DataType.BFLOAT16) {
            double[] ed = expected.dup('c').castTo(DataType.DOUBLE).data().asDouble();
            double[] ad = actual.dup('c').castTo(DataType.DOUBLE).data().asDouble();
            for (int i = 0; i < ed.length; i++) {
                boolean bothNaN = Double.isNaN(ed[i]) && Double.isNaN(ad[i]);
                boolean sameBits = Double.doubleToLongBits(ed[i]) == Double.doubleToLongBits(ad[i]);
                assertTrue(bothNaN || sameBits, context + ": element " + i + " expected=" + ed[i]
                        + " (bits=" + Double.doubleToLongBits(ed[i]) + ") actual=" + ad[i]
                        + " (bits=" + Double.doubleToLongBits(ad[i]) + ")");
            }
        } else {
            long[] el = expected.dup('c').data().asLong();
            long[] al = actual.dup('c').data().asLong();
            assertArrayEquals(el, al, context);
        }
    }

    /** Asserts {@code action} throws a clean {@code DeclarableOp::validateDataTypes} rejection
     *  ("Op: [opName]...", DeclarableOp.cpp ~808-829) rather than the {@code
     *  BUILD_SINGLE_SELECTOR} default-branch crash (type_boilerplate.h:1138-1148, whose message
     *  comes from {@code DataTypeValidation::getDataTypeErrorMessage} instead: "is not available
     *  in this build" / "type is valid and compiled" / a "\nContext: " suffix). The mergeadd/
     *  mergeavg descriptors exist to produce the former instead of the latter, so this checks
     *  which rejection happened, not just that "something threw." */
    private static void assertCleanValidationRejection(String opName, Executable action) {
        RuntimeException ex = assertThrows(RuntimeException.class, action,
                opName + " must reject an out-of-set dtype, not silently succeed or crash unclearly");
        String message = ex.getMessage();
        assertNotNull(message, opName + ": rejection exception had no message");
        assertTrue(message.contains("Op: [" + opName + "]"),
                opName + ": expected a DeclarableOp::validateDataTypes rejection (\"Op: [" + opName
                        + "]...\"), got: " + message);
        assertFalse(message.contains("is valid and compiled") || message.contains("not available in this build")
                        || message.contains("\nContext: "),
                opName + ": rejection reached the BUILD_SINGLE_SELECTOR crash path instead of the clean "
                        + "validateDataTypes rejection: " + message);
    }

    /** Builds {@code arity} operands of shape {@link #SHAPE}; operand k's value at flat
     *  (row-major) position p is {@code SPACING*p + k} -- strictly increasing in k at every
     *  fixed p, so the winning operand at every position is always k = arity-1, independent of
     *  p. Every expected-value formula below (mergemax/mergeadd/mergeavg/mergemaxindex, forward
     *  and backward) is derived from this one fact. */
    private static INDArray[] buildRampOperands(DataType dtype, int arity) {
        INDArray[] out = new INDArray[arity];
        for (int k = 0; k < arity; k++) {
            double[] vals = new double[SHAPE_LEN];
            for (int p = 0; p < SHAPE_LEN; p++) {
                vals[p] = SPACING * p + k;
            }
            out[k] = fromValues(dtype, vals);
        }
        return out;
    }

    private static INDArray fromValues(DataType dtype, double[] values) {
        return Nd4j.create(values).reshape(SHAPE).castTo(dtype);
    }

    private static Stream<Arguments> arityXDtype(DataType[] dtypes) {
        List<Arguments> out = new ArrayList<>();
        for (int arity : ARITIES) {
            for (DataType dtype : dtypes) {
                out.add(Arguments.of(arity, dtype));
            }
        }
        return out.stream();
    }

    static Stream<Arguments> numericCases() {
        return arityXDtype(NUMERIC_DTYPES);
    }

    static Stream<Arguments> floatCases() {
        return arityXDtype(FLOAT_DTYPES);
    }

    static Stream<LaneUnderTest> lanes() {
        return Stream.of(LANES);
    }

    /** Runs the graph twice under {@code lane.mode} (replay stability), bit-exact against the
     *  independently derived {@code expected}, then holds the lane to its live coverage verdict for
     *  the row at its input dtype ({@link LaneUnderTest#assertCoverageContract}), with the in-lane
     *  output bit-exact too. */
    private void assertLaneMatchesExpected(LaneUnderTest lane, String opName, INDArray[] inputs, INDArray expected,
                                            Function<SDVariable[], SDVariable> graphBuilder) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                             | lane.proofDiagnosticCategories())) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            SDVariable[] vars = new SDVariable[inputs.length];
            for (int i = 0; i < inputs.length; i++) {
                vars[i] = sd.var("in" + i, inputs[i]);
            }
            SDVariable out = graphBuilder.apply(vars);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String context = lane + ":" + opName + ":dtypeContract:" + expected.dataType();
            Runnable restoreEnv = lane.applyEnvironment();
            // Pinned before the first, compiling call, by the verdict the contract holds the lane to.
            LaneUnderTest.LanePin pin = lane.pinForVerdict(sd, opName, inputs[0].dataType(), context);
            try {
                for (int run = 0; run < 2; run++) {
                    Map<String, INDArray> result;
                    try {
                        result = sd.output(Collections.emptyMap(), out.name());
                    } catch (RuntimeException failure) {
                        throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(opName), context);
                    }
                    assertBitExact(expected, result.get(out.name()), context + ":run=" + run);
                }
                String outName = out.name();
                lane.assertCoverageContract(sd, opName, inputs[0].dataType(),
                        () -> sd.output(Collections.emptyMap(), outName).get(outName),
                        inLane -> assertBitExact(expected, inLane, context + ":inLane"), context);
            } finally {
                pin.close();
                restoreEnv.run();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ==================================================================
    // mergemax: forward + backward dtype matrix (NUMERIC_DTYPES; BOOL has its own golden tests)
    // ==================================================================

    @ParameterizedTest(name = "mergemax-arity{0}-{1}")
    @MethodSource("numericCases")
    void mergeMaxDtypeMatchesNative(int arity, DataType dtype) {
        INDArray[] inputs = buildRampOperands(dtype, arity);
        double[] expectedVals = new double[SHAPE_LEN];
        for (int p = 0; p < SHAPE_LEN; p++) {
            expectedVals[p] = SPACING * p + (arity - 1);
        }
        INDArray expected = fromValues(dtype, expectedVals);
        INDArray actual = Nd4j.create(dtype, SHAPE);
        nativeEagerExec(new MergeMax(inputs), actual);
        assertBitExact(expected, actual, "mergemax:arity=" + arity + ":" + dtype);
    }

    @ParameterizedTest(name = "mergemax_bp-arity{0}-{1}")
    @MethodSource("numericCases")
    void mergeMaxBpDtypeMatchesNative(int arity, DataType dtype) {
        INDArray[] inputs = buildRampOperands(dtype, arity);
        double[] gradVals = new double[SHAPE_LEN];
        for (int p = 0; p < SHAPE_LEN; p++) {
            gradVals[p] = 100.0 + p;
        }
        INDArray grad = fromValues(dtype, gradVals);
        INDArray[] withGrad = Arrays.copyOf(inputs, arity + 1);
        withGrad[arity] = grad;
        INDArray[] outputs = new INDArray[arity];
        for (int k = 0; k < arity; k++) {
            outputs[k] = Nd4j.create(dtype, SHAPE);
        }
        nativeEagerExec(new DynamicCustomOp("mergemax_bp", withGrad, outputs), outputs);

        INDArray zeros = fromValues(dtype, new double[SHAPE_LEN]);
        for (int k = 0; k < arity; k++) {
            INDArray expectedK = (k == arity - 1) ? grad : zeros;
            assertBitExact(expectedK, outputs[k], "mergemax_bp:arity=" + arity + ":" + dtype + ":output" + k);
        }
    }

    /** max(false, true) == true: with only two values, mergemax's fold-from-input(0) winner
     *  rule (operand > acc) degenerates to logical OR. */
    @Test
    void mergeMaxBoolWinnerIsLogicalOr() {
        INDArray a = fromValues(DataType.BOOL, new double[]{0, 1, 0, 0});
        INDArray b = fromValues(DataType.BOOL, new double[]{0, 0, 1, 1});
        INDArray expected = fromValues(DataType.BOOL, new double[]{0, 1, 1, 1});
        INDArray actual = Nd4j.create(DataType.BOOL, SHAPE);
        nativeEagerExec(new MergeMax(a, b), actual);
        assertBitExact(expected, actual, "mergemax:bool");
    }

    /** Same a/b as {@link #mergeMaxBoolWinnerIsLogicalOr}: a wins (keeps the accumulator) at
     *  positions 0-1, b wins at positions 2-3. mergemax_bp routes the gradient to whichever
     *  operand won, zero elsewhere -- exercised here with a BOOL gradient too (helpers/cpu/
     *  merge.cpp mergeMaxBp_ / helpers/cuda/merge.cu's are SD_COMMON_TYPES-templated, so BOOL is
     *  a real instantiation, not a gap). */
    @Test
    void mergeMaxBpBoolRoutesGradientByWinner() {
        INDArray a = fromValues(DataType.BOOL, new double[]{0, 1, 0, 0});
        INDArray b = fromValues(DataType.BOOL, new double[]{0, 0, 1, 1});
        INDArray grad = fromValues(DataType.BOOL, new double[]{1, 0, 1, 0});
        INDArray outA = Nd4j.create(DataType.BOOL, SHAPE);
        INDArray outB = Nd4j.create(DataType.BOOL, SHAPE);
        nativeEagerExec(new DynamicCustomOp("mergemax_bp", new INDArray[]{a, b, grad}, new INDArray[]{outA, outB}),
                outA, outB);

        INDArray expectedA = fromValues(DataType.BOOL, new double[]{1, 0, 0, 0});
        INDArray expectedB = fromValues(DataType.BOOL, new double[]{0, 0, 1, 0});
        assertBitExact(expectedA, outA, "mergemax_bp:bool:outputA");
        assertBitExact(expectedB, outB, "mergemax_bp:bool:outputB");
    }

    // No BOOL/int/float rejection test for mergemax/mergemax_bp: {ALL_FLOATS, ALL_INTS, BOOL}
    // (= SD_COMMON_TYPES) admits every numeric and bool dtype, so no such operand is outside
    // the set.

    // ==================================================================
    // mergemax KernelSpec lane cells -- proves the row's dtype mask actually compiles
    // ==================================================================

    /** BOOL is admitted into mergemax's KernelSpec row via {@code
     *  builtinDescribedBoolSignature} (see class javadoc). Each lane in {@link #LANES} is held to
     *  exactly what the live catalog promises for (mergemax, BOOL), not an unconditional
     *  assumption that every lane compiles it. */
    @ParameterizedTest(name = "{0}-mergemax-bool-lane")
    @MethodSource("lanes")
    void mergeMaxBoolLaneEmission(LaneUnderTest lane) {
        lane.requireRunnable();
        INDArray a = fromValues(DataType.BOOL, new double[]{0, 1, 0, 0});
        INDArray b = fromValues(DataType.BOOL, new double[]{0, 0, 1, 1});
        INDArray expected = fromValues(DataType.BOOL, new double[]{0, 1, 1, 1});
        assertLaneMatchesExpected(lane, "mergemax", new INDArray[]{a, b}, expected,
                vars -> new MergeMax(vars[0].getSameDiff(), vars).outputVariable());
    }

    @ParameterizedTest(name = "{0}-mergemax-int64-lane")
    @MethodSource("lanes")
    void mergeMaxInt64LaneEmission(LaneUnderTest lane) {
        lane.requireRunnable();
        int arity = 2;
        INDArray[] inputs = buildRampOperands(DataType.INT64, arity);
        double[] expectedVals = new double[SHAPE_LEN];
        for (int p = 0; p < SHAPE_LEN; p++) {
            expectedVals[p] = SPACING * p + (arity - 1);
        }
        INDArray expected = fromValues(DataType.INT64, expectedVals);
        assertLaneMatchesExpected(lane, "mergemax", inputs, expected,
                vars -> new MergeMax(vars[0].getSameDiff(), vars).outputVariable());
    }

    // ==================================================================
    // mergeadd: forward + backward dtype matrix (NUMERIC_DTYPES; BOOL pinned separately below)
    // ==================================================================

    @ParameterizedTest(name = "mergeadd-arity{0}-{1}")
    @MethodSource("numericCases")
    void mergeAddDtypeMatchesNative(int arity, DataType dtype) {
        INDArray[] inputs = buildRampOperands(dtype, arity);
        double sumK = arity * (arity - 1) / 2.0;
        double[] expectedVals = new double[SHAPE_LEN];
        for (int p = 0; p < SHAPE_LEN; p++) {
            expectedVals[p] = SPACING * arity * p + sumK;
        }
        INDArray expected = fromValues(dtype, expectedVals);
        INDArray actual = Nd4j.create(dtype, SHAPE);
        nativeEagerExec(new MergeAddOp(inputs, null), actual);
        assertBitExact(expected, actual, "mergeadd:arity=" + arity + ":" + dtype);
    }

    @ParameterizedTest(name = "mergeadd_bp-arity{0}-{1}")
    @MethodSource("numericCases")
    void mergeAddBpDtypeMatchesNative(int arity, DataType dtype) {
        INDArray[] inputs = buildRampOperands(dtype, arity);
        double[] gradVals = new double[SHAPE_LEN];
        for (int p = 0; p < SHAPE_LEN; p++) {
            gradVals[p] = 100.0 + p;
        }
        INDArray grad = fromValues(dtype, gradVals);
        INDArray[] withGrad = Arrays.copyOf(inputs, arity + 1);
        withGrad[arity] = grad;
        INDArray[] outputs = new INDArray[arity];
        for (int k = 0; k < arity; k++) {
            outputs[k] = Nd4j.create(dtype, SHAPE);
        }
        nativeEagerExec(new DynamicCustomOp("mergeadd_bp", withGrad, outputs), outputs);

        for (int k = 0; k < arity; k++) {
            assertBitExact(grad, outputs[k], "mergeadd_bp:arity=" + arity + ":" + dtype + ":output" + k);
        }
    }

    /** BOOL is in mergeadd's domain: DECLARE_TYPES(mergeadd) states {ALL_FLOATS, ALL_INTS, BOOL}
     *  and both helpers (helpers/cpu/merge.cpp, helpers/cuda/merge.cu mergeAdd_) select over
     *  SD_COMMON_TYPES. The sum is C++'s: each bool operand promotes to int and the store through
     *  bool is {@code != 0}, so the fold is the logical OR. Every (a, b) pair appears once. */
    @Test
    void mergeAddBoolIsLogicalOr() {
        INDArray a = fromValues(DataType.BOOL, new double[]{0, 1, 0, 1});
        INDArray b = fromValues(DataType.BOOL, new double[]{0, 0, 1, 1});
        INDArray expected = fromValues(DataType.BOOL, new double[]{0, 1, 1, 1});
        INDArray out = Nd4j.create(DataType.BOOL, SHAPE);
        nativeEagerExec(new MergeAddOp(a, b), out);
        assertBitExact(expected, out, "mergeadd:BOOL");
    }

    /** mergeadd_bp at BOOL: helpers::mergeAddBp (SD_COMMON_TYPES) broadcasts the incoming
     *  gradient to every operand's output unchanged, as at every other dtype. */
    @Test
    void mergeAddBpBoolBroadcastsTheGradient() {
        INDArray a = fromValues(DataType.BOOL, new double[]{0, 1, 0, 1});
        INDArray b = fromValues(DataType.BOOL, new double[]{0, 0, 1, 1});
        INDArray grad = fromValues(DataType.BOOL, new double[]{1, 0, 1, 1});
        INDArray outA = Nd4j.create(DataType.BOOL, SHAPE);
        INDArray outB = Nd4j.create(DataType.BOOL, SHAPE);
        DynamicCustomOp bp = new DynamicCustomOp("mergeadd_bp", new INDArray[]{a, b, grad},
                new INDArray[]{outA, outB});
        nativeEagerExec(bp, outA, outB);
        assertBitExact(grad, outA, "mergeadd_bp:BOOL:output0");
        assertBitExact(grad, outB, "mergeadd_bp:BOOL:output1");
    }

    // ==================================================================
    // mergeadd KernelSpec lane cell -- lane emission holds under the {ALL_FLOATS, ALL_INTS, BOOL}
    // descriptor
    // ==================================================================

    @ParameterizedTest(name = "{0}-mergeadd-int64-lane")
    @MethodSource("lanes")
    void mergeAddInt64LaneEmission(LaneUnderTest lane) {
        lane.requireRunnable();
        int arity = 2;
        INDArray[] inputs = buildRampOperands(DataType.INT64, arity);
        double sumK = arity * (arity - 1) / 2.0;
        double[] expectedVals = new double[SHAPE_LEN];
        for (int p = 0; p < SHAPE_LEN; p++) {
            expectedVals[p] = SPACING * arity * p + sumK;
        }
        INDArray expected = fromValues(DataType.INT64, expectedVals);
        assertLaneMatchesExpected(lane, "mergeadd", inputs, expected,
                vars -> new MergeAddOp(vars[0].getSameDiff(), vars).outputVariable());
    }

    // ==================================================================
    // mergeavg: forward + backward dtype matrix (FLOAT_DTYPES only)
    // ==================================================================

    @ParameterizedTest(name = "mergeavg-arity{0}-{1}")
    @MethodSource("floatCases")
    void mergeAvgDtypeMatchesNative(int arity, DataType dtype) {
        INDArray[] inputs = buildRampOperands(dtype, arity);
        double meanK = (arity - 1) / 2.0;
        double[] expectedVals = new double[SHAPE_LEN];
        for (int p = 0; p < SHAPE_LEN; p++) {
            expectedVals[p] = SPACING * p + meanK;
        }
        INDArray expected = fromValues(dtype, expectedVals);
        INDArray actual = Nd4j.create(dtype, SHAPE);
        nativeEagerExec(new MergeAvg(inputs), actual);
        assertBitExact(expected, actual, "mergeavg:arity=" + arity + ":" + dtype);
    }

    @ParameterizedTest(name = "mergeavg_bp-arity{0}-{1}")
    @MethodSource("floatCases")
    void mergeAvgBpDtypeMatchesNative(int arity, DataType dtype) {
        INDArray[] inputs = buildRampOperands(dtype, arity);
        double[] gradVals = new double[SHAPE_LEN];
        for (int p = 0; p < SHAPE_LEN; p++) {
            // A multiple of arity so grad/arity is exact in every float dtype (including
            // BFLOAT16's narrow mantissa) -- no rounding ambiguity in the assertion below.
            gradVals[p] = arity * (p + 1);
        }
        INDArray grad = fromValues(dtype, gradVals);
        INDArray[] withGrad = Arrays.copyOf(inputs, arity + 1);
        withGrad[arity] = grad;
        INDArray[] outputs = new INDArray[arity];
        for (int k = 0; k < arity; k++) {
            outputs[k] = Nd4j.create(dtype, SHAPE);
        }
        nativeEagerExec(new DynamicCustomOp("mergeavg_bp", withGrad, outputs), outputs);

        double[] expectedVals = new double[SHAPE_LEN];
        for (int p = 0; p < SHAPE_LEN; p++) {
            expectedVals[p] = p + 1;
        }
        INDArray expected = fromValues(dtype, expectedVals);
        for (int k = 0; k < arity; k++) {
            assertBitExact(expected, outputs[k], "mergeavg_bp:arity=" + arity + ":" + dtype + ":output" + k);
        }
    }

    /** A mean is never meaningfully integer -- mergeAvg_ has no SD_INTEGER_TYPES instantiation
     *  on either backend, so an integer input must cleanly reject at validateDataTypes. */
    @Test
    void mergeAvgRejectsIntCleanly() {
        INDArray a = Nd4j.create(DataType.INT32, SHAPE);
        INDArray b = Nd4j.create(DataType.INT32, SHAPE);
        INDArray out = Nd4j.create(DataType.INT32, SHAPE);
        assertCleanValidationRejection("mergeavg", () -> nativeEagerExec(new MergeAvg(a, b), out));
    }

    @Test
    void mergeAvgRejectsBoolCleanly() {
        INDArray a = Nd4j.create(DataType.BOOL, SHAPE);
        INDArray b = Nd4j.create(DataType.BOOL, SHAPE);
        INDArray out = Nd4j.create(DataType.BOOL, SHAPE);
        assertCleanValidationRejection("mergeavg", () -> nativeEagerExec(new MergeAvg(a, b), out));
    }

    /** The Java layer of the same contract: {@code MergeAvg.calculateOutputDataTypes} (SameDiff
     *  dtype inference, consulted at graph build time before any native execution) rejects a
     *  non-FP input with {@code IllegalStateException} ("mergeavg requires floating point
     *  inputs...") instead of promising an output dtype the float-only native descriptor would
     *  refuse later. */
    @Test
    void mergeAvgGraphBuildRejectsIntCleanly() {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable a = sd.var("a", Nd4j.create(DataType.INT64, SHAPE));
            SDVariable b = sd.var("b", Nd4j.create(DataType.INT64, SHAPE));
            IllegalStateException ex = assertThrows(IllegalStateException.class,
                    () -> new MergeAvg(sd, a, b).outputVariable().dataType(),
                    "mergeavg graph construction must reject an INT64 input at dtype-inference "
                            + "time, not silently promise a float output the native op will later refuse");
            assertTrue(ex.getMessage() != null && ex.getMessage().toLowerCase().contains("floating point"),
                    "expected a floating-point-requirement message, got: " + ex.getMessage());
        }
    }

    @Test
    void mergeAvgBpRejectsIntCleanly() {
        INDArray a = Nd4j.create(DataType.INT32, SHAPE);
        INDArray b = Nd4j.create(DataType.INT32, SHAPE);
        INDArray grad = Nd4j.create(DataType.INT32, SHAPE);
        INDArray outA = Nd4j.create(DataType.INT32, SHAPE);
        INDArray outB = Nd4j.create(DataType.INT32, SHAPE);
        DynamicCustomOp bp = new DynamicCustomOp("mergeavg_bp", new INDArray[]{a, b, grad},
                new INDArray[]{outA, outB});
        assertCleanValidationRejection("mergeavg_bp", () -> nativeEagerExec(bp, outA, outB));
    }

    @Test
    void mergeAvgBpRejectsBoolCleanly() {
        INDArray a = Nd4j.create(DataType.BOOL, SHAPE);
        INDArray b = Nd4j.create(DataType.BOOL, SHAPE);
        INDArray grad = Nd4j.create(DataType.BOOL, SHAPE);
        INDArray outA = Nd4j.create(DataType.BOOL, SHAPE);
        INDArray outB = Nd4j.create(DataType.BOOL, SHAPE);
        DynamicCustomOp bp = new DynamicCustomOp("mergeavg_bp", new INDArray[]{a, b, grad},
                new INDArray[]{outA, outB});
        assertCleanValidationRejection("mergeavg_bp", () -> nativeEagerExec(bp, outA, outB));
    }

    // ==================================================================
    // mergeavg KernelSpec lane cell
    // ==================================================================

    @ParameterizedTest(name = "{0}-mergeavg-float-lane")
    @MethodSource("lanes")
    void mergeAvgFloatLaneEmission(LaneUnderTest lane) {
        lane.requireRunnable();
        int arity = 2;
        DataType dtype = DataType.FLOAT;
        INDArray[] inputs = buildRampOperands(dtype, arity);
        double meanK = (arity - 1) / 2.0;
        double[] expectedVals = new double[SHAPE_LEN];
        for (int p = 0; p < SHAPE_LEN; p++) {
            expectedVals[p] = SPACING * p + meanK;
        }
        INDArray expected = fromValues(dtype, expectedVals);
        assertLaneMatchesExpected(lane, "mergeavg", inputs, expected,
                vars -> new MergeAvg(vars[0].getSameDiff(), vars).outputVariable());
    }

    // ==================================================================
    // mergemaxindex: included for the family's full contract coverage
    // ==================================================================

    @ParameterizedTest(name = "mergemaxindex-arity{0}-{1}")
    @MethodSource("numericCases")
    void mergeMaxIndexDtypeMatchesNative(int arity, DataType dtype) {
        INDArray[] inputs = buildRampOperands(dtype, arity);
        double[] expectedVals = new double[SHAPE_LEN];
        for (int p = 0; p < SHAPE_LEN; p++) {
            expectedVals[p] = arity - 1;
        }
        INDArray expected = fromValues(DataType.INT64, expectedVals);
        INDArray actual = Nd4j.create(DataType.INT64, SHAPE);
        nativeEagerExec(new MergeMaxIndex(inputs, DataType.INT64), actual);
        assertBitExact(expected, actual, "mergemaxindex:arity=" + arity + ":" + dtype);
    }

    /** mergemaxindex's input domain is {ALL_INTS, ALL_FLOATS} (SD_NUMERIC_TYPES) -- BOOL is
     *  outside it on both backends, same as mergeadd. */
    @Test
    void mergeMaxIndexRejectsBoolCleanly() {
        INDArray a = Nd4j.create(DataType.BOOL, SHAPE);
        INDArray b = Nd4j.create(DataType.BOOL, SHAPE);
        INDArray out = Nd4j.create(DataType.INT64, SHAPE);
        assertCleanValidationRejection("mergemaxindex",
                () -> nativeEagerExec(new MergeMaxIndex(new INDArray[]{a, b}, DataType.INT64), out));
    }

    // ==================================================================
    // mergemaxindex KernelSpec lane cell
    // ==================================================================

    @ParameterizedTest(name = "{0}-mergemaxindex-int64-lane")
    @MethodSource("lanes")
    void mergeMaxIndexInt64LaneEmission(LaneUnderTest lane) {
        lane.requireRunnable();
        int arity = 2;
        INDArray[] inputs = buildRampOperands(DataType.INT64, arity);
        double[] expectedVals = new double[SHAPE_LEN];
        for (int p = 0; p < SHAPE_LEN; p++) {
            expectedVals[p] = arity - 1;
        }
        INDArray expected = fromValues(DataType.INT64, expectedVals);
        // MergeMaxIndex's (SameDiff, SDVariable[], DataType) constructor marks SameDiff
        // @NonNull (see class javadoc) -- retrieve the real graph instead of passing null.
        assertLaneMatchesExpected(lane, "mergemaxindex", inputs, expected,
                vars -> new MergeMaxIndex(vars[0].getSameDiff(), vars, DataType.INT64).outputVariable());
    }
}
