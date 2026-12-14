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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.shape.Cross;
import org.nd4j.linalg.api.ops.impl.shape.MergeAvg;
import org.nd4j.linalg.api.ops.impl.shape.MergeMax;
import org.nd4j.linalg.api.ops.impl.shape.MergeMaxIndex;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MergeAddOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Lane-matrix parity coverage for {@code cross}, {@code mergemax}, {@code mergeadd},
 * {@code mergeavg} and {@code mergemaxindex}, following {@link DenseRecurrenceLaneParityTest}'s
 * oracle-vs-lane template. The oracle is one native-eager run with helpers disabled per {@code
 * OpContext} ({@link #nativeEagerExec}, the ADR-0141 oracle contract -- a per-context toggle, so
 * this file never perturbs the global helpers flag other tests in the JVM depend on). Each cell
 * then runs DSP with {@code sd.setGraphExecutionMode(lane.mode)}, bit-exact against the oracle,
 * and is held to the lane's live {@code COVERAGE} verdict for the row at its input dtype through
 * {@link LaneUnderTest#assertCoverageContract}: an admitted row selects the lane for the plan,
 * its in-lane output must itself be bit-exact, and EMIT/SUPPLY/DECLINE each get their own proof.
 * The catalog is the only admission authority; no lane/op list is kept here.
 *
 * <p>Semantics the oracle pins: {@code mergemax} is NaN-first (ADR-0182, the shared
 * {@code sd_mergeMaxWins} rule): a NaN accumulator is never displaced, a NaN operand displaces any
 * non-NaN accumulator, otherwise the operand must be strictly greater, so -0.0 then +0.0 keeps -0.0
 * and the first NaN operand wins with its exact bits;
 * {@code mergemaxindex} advances its index on the same winner condition, so ties keep the first
 * operand; {@code mergeavg} is float-only, matching {@code DECLARE_TYPES(mergeavg)}; {@code cross}
 * reads its operands' last axis through {@code ExprOp::INPUT_SHIFTED}, exercised over contiguous,
 * strided, permuted and offset layouts. Those operands are fed as placeholders: {@code SameDiff.var}
 * compacts a view into a C-contiguous copy, so a variable would never reach the lane in its layout;
 * each non-contiguous case asserts its operands' strides are not the C-default ones before it runs.
 */
class CrossMergeLaneParityTest {

    private static final long SEED = 20261021L;

    /** The five lanes {@code cross}/{@code mergemax}/{@code mergeadd}/{@code mergeavg}/
     *  {@code mergemaxindex} are in scope here; deliberately excludes
     *  ONEDNN_GRAPH, OPENVINO and TPU, which this class does not cover. */
    private static final LaneUnderTest[] LANES = {
            LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON, LaneUnderTest.NVRTC,
            LaneUnderTest.PTX, LaneUnderTest.VULKAN
    };

    /** cross is SD_NUMERIC_TYPES-templated on both the single-vector (helpers/cross.h) and
     *  batched (helpers/cpu/cross.cpp, helpers/cuda/cross.cu, SD_NUMERIC_TYPES-instantiated)
     *  paths -- no BOOL, every other numeric kind is in scope. */
    private static final DataType[] CROSS_DTYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
            DataType.INT32, DataType.INT64, DataType.UINT8, DataType.UINT64
    };

    /** merge.cpp's mergeMax_/mergeAdd_ are SD_NUMERIC_TYPES-only (native rejects BOOL, so a row
     *  mask without BOOL is correct parity, not a gap to widen); mergeMaxIndex_'s input domain is
     *  the same SD_NUMERIC_TYPES. mergeavg is intentionally narrower (see {@link
     *  #MERGE_AVG_DTYPES}) and does NOT draw from this array. Kept smaller than {@link
     *  #CROSS_DTYPES} to bound the matrix; HALF/UINT64 are still exercised for mergemax
     *  specifically by the dedicated single-case tests below. */
    private static final DataType[] MERGE_DTYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.INT64, DataType.UINT8
    };

    /** mergeavg's descriptor is {@code {ALL_FLOATS}} only (merge_avg.cpp's {@code
     *  DECLARE_TYPES(mergeavg)}) -- unlike mergemax/mergeadd/mergemaxindex (SD_NUMERIC_TYPES/
     *  SD_COMMON_TYPES), mergeavg has no integer kernel on either backend. Derived by filtering
     *  {@link #MERGE_DTYPES} down to float kinds instead of hand-copying a second literal list,
     *  so the two arrays cannot drift apart: sharing {@link #MERGE_DTYPES} with the other three
     *  ops would hand mergeavg INT64/UINT8 inputs its descriptor rejects. */
    private static final DataType[] MERGE_AVG_DTYPES = Arrays.stream(MERGE_DTYPES)
            .filter(DataType::isFPType)
            .toArray(DataType[]::new);

    private static final int[] ARITIES = {2, 3, 5};

    private enum CrossLayout { CONTIGUOUS, STRIDED_LEADING_AXIS, PERMUTED_LAST_AXIS, OFFSET_MIDDLE_SLICE }

    // ==================================================================
    // Shared helpers
    // ==================================================================

    /** Native ground truth via a real eager execution with helpers disabled through a scoped
     *  {@link OpContext} (never the global {@code Nd4j.getEnvironment().allowHelpers(false)}
     *  toggle -- other tests running concurrently in this JVM must not observe it). Mirrors
     *  {@code DenseRecurrenceLaneParityTest#nativeLstmLayer}'s own {@code OpContext} idiom. */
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
     *  distinguishing -0.0 from +0.0 via raw bits) -- bit-exact against native helpers-off,
     *  not an approximate tolerance. Integer kinds (including UINT64, where a
     *  Java {@code long} may not represent the logical unsigned magnitude but always represents
     *  the same 64 raw bits) go through {@code asLong()}; everything else goes through {@code
     *  asDouble()} after a lossless widening cast. */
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

    /** One (4,3)-shaped cross operand (last axis length 3, the stencil axis) in one of four
     *  physically distinct layouts, all representing the same logical shape so a/b built with
     *  the same {@link CrossLayout} always satisfy cross's {@code setSameMode(true)} shape
     *  check. Values are drawn small ([1,10)) and cast after generation so every {@link
     *  #CROSS_DTYPES} entry, including UINT8, stays overflow-free before the op's own
     *  int64-widened arithmetic (helpers/cross.h) runs. */
    private static INDArray buildCrossOperand(DataType dtype, CrossLayout layout, long seedOffset) {
        Nd4j.getRandom().setSeed(SEED + seedOffset);
        switch (layout) {
            case CONTIGUOUS:
                return Nd4j.rand(DataType.FLOAT, 4, 3).mul(9).add(1).castTo(dtype);
            case STRIDED_LEADING_AXIS: {
                // Last axis (the stencil axis) stays contiguous; the leading axis is a
                // step-2 slice over a wider backing array, so its stride is 6, not 3.
                INDArray base = Nd4j.rand(DataType.FLOAT, 8, 3).mul(9).add(1).castTo(dtype);
                return base.get(NDArrayIndex.interval(0, 2, 8), NDArrayIndex.all());
            }
            case PERMUTED_LAST_AXIS: {
                // permute makes the stencil axis itself the non-contiguous one (stride 4).
                INDArray base = Nd4j.rand(DataType.FLOAT, 3, 4).mul(9).add(1).castTo(dtype);
                return base.permute(1, 0);
            }
            case OFFSET_MIDDLE_SLICE: {
                // "cross on a non-last-axis-contiguous view": a nonzero-base-offset view
                // through a middle axis, last axis still contiguous but the leading axis's
                // stride (15) no longer equals its own extent times the last axis's.
                INDArray base = Nd4j.rand(DataType.FLOAT, 4, 5, 3).mul(9).add(1).castTo(dtype);
                return base.get(NDArrayIndex.all(), NDArrayIndex.point(2), NDArrayIndex.all());
            }
            default:
                throw new IllegalStateException("unhandled layout " + layout);
        }
    }

    private static INDArray[] buildMergeOperands(DataType dtype, int arity, long seedOffset, long... shape) {
        INDArray[] out = new INDArray[arity];
        for (int i = 0; i < arity; i++) {
            Nd4j.getRandom().setSeed(SEED + seedOffset + i);
            out[i] = Nd4j.rand(DataType.FLOAT, shape).mul(9).add(1).castTo(dtype);
        }
        return out;
    }

    /**
     * Holds the lane to its live coverage verdict for {@code opName} ({@link
     * LaneUnderTest#assertCoverageContract}), with the in-lane output bit-exact against the native
     * oracle. The row is probed at its input dtype, even for {@code mergemaxindex} whose output is
     * an index type.
     */
    private static void assertCoverageContract(LaneUnderTest lane, String opName, DataType probeDtype, SameDiff sd,
                                               String outName, INDArray expected, String context) {
        assertCoverageContract(lane, opName, probeDtype, sd, Collections.emptyMap(), outName, expected, context);
    }

    /** {@link #assertCoverageContract(LaneUnderTest, String, DataType, SameDiff, String, INDArray, String)} for a
     *  graph whose operands are placeholders, fed from {@code feeds} on every call. */
    private static void assertCoverageContract(LaneUnderTest lane, String opName, DataType probeDtype, SameDiff sd,
                                               Map<String, INDArray> feeds, String outName, INDArray expected,
                                               String context) {
        lane.assertCoverageContract(sd, opName, probeDtype,
                () -> sd.output(feeds, outName).get(outName),
                inLane -> assertBitExact(expected, inLane, context + ":inLane"), context);
    }

    /** One run of the plan under {@code pin}: a failure naming another op's pinned rule is that op's red, not
     *  {@code opName}'s ({@link LaneUnderTest.LanePin#attributed}). */
    private static Map<String, INDArray> pinnedRun(LaneUnderTest.LanePin pin, SameDiff sd, String outName,
                                                   String opName, String context) {
        return pinnedRun(pin, sd, Collections.emptyMap(), outName, opName, context);
    }

    /** {@link #pinnedRun(LaneUnderTest.LanePin, SameDiff, String, String, String)} over placeholder {@code feeds}. */
    private static Map<String, INDArray> pinnedRun(LaneUnderTest.LanePin pin, SameDiff sd,
                                                   Map<String, INDArray> feeds, String outName, String opName,
                                                   String context) {
        try {
            return sd.output(feeds, outName);
        } catch (RuntimeException failure) {
            throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(opName), context);
        }
    }

    /** A non-contiguous layout must reach the lane non-contiguous: its operand's strides may not be C-default. */
    private static void requireCrossLayout(INDArray operand, CrossLayout layout, String context) {
        if (layout == CrossLayout.CONTIGUOUS) return;
        assertFalse(Arrays.equals(operand.stride(), ArrayUtil.calcStrides(operand.shape())),
                context + ": the " + layout + " operand has C-contiguous strides " + Arrays.toString(operand.stride()));
    }

    // ==================================================================
    // cross: lane x dtype x layout
    // ==================================================================

    static Stream<Arguments> crossCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (DataType dtype : CROSS_DTYPES) {
                for (CrossLayout layout : CrossLayout.values()) {
                    out.add(Arguments.of(lane, dtype, layout));
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}-cross-{1}-{2}")
    @MethodSource("crossCases")
    void testCrossLaneMatrix(LaneUnderTest lane, DataType dtype, CrossLayout layout) {
        lane.requireRunnable();
        INDArray a = buildCrossOperand(dtype, layout, 1);
        INDArray b = buildCrossOperand(dtype, layout, 101);
        String context = lane + ":cross:" + dtype + ":" + layout;
        requireCrossLayout(a, layout, context + ":a");
        requireCrossLayout(b, layout, context + ":b");

        INDArray expected = Nd4j.create(dtype, 4, 3);
        nativeEagerExec(new Cross(a, b), expected);

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                             | lane.proofDiagnosticCategories())) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            // Placeholders, not sd.var: SameDiff.var compacts a view into a C-contiguous copy, so the strided,
            // permuted and offset layouts would never reach the lane. A placeholder's feed keeps its strides.
            SDVariable av = sd.placeHolder("a", dtype, 4, 3);
            SDVariable bv = sd.placeHolder("b", dtype, 4, 3);
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put("a", a);
            feeds.put("b", b);
            SDVariable out = new Cross(sd, av, bv).outputVariable();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Runnable restoreEnv = lane.applyEnvironment();
            // Pinned before the first, compiling call, by the verdict the contract holds the lane to.
            LaneUnderTest.LanePin pin = lane.pinForVerdict(sd, "cross", dtype, context);
            try {
                for (int run = 0; run < 2; run++) {
                    Map<String, INDArray> result = pinnedRun(pin, sd, feeds, out.name(), "cross", context);
                    assertBitExact(expected, result.get(out.name()), context + ":run=" + run);
                }
                assertCoverageContract(lane, "cross", dtype, sd, feeds, out.name(), expected, context);
            } finally {
                pin.close();
                restoreEnv.run();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ==================================================================
    // mergemax / mergeadd / mergeavg / mergemaxindex: lane x arity x dtype
    // ==================================================================

    static Stream<Arguments> mergeCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (int arity : ARITIES) {
                for (DataType dtype : MERGE_DTYPES) {
                    out.add(Arguments.of(lane, arity, dtype));
                }
            }
        }
        return out.stream();
    }

    /** mergeavg-only counterpart of {@link #mergeCases()}: draws from {@link #MERGE_AVG_DTYPES}
     *  (the float-only subset of {@link #MERGE_DTYPES}) instead of the full set, since mergeavg's
     *  descriptor admits {@code ALL_FLOATS} only -- see {@link #MERGE_AVG_DTYPES}'s javadoc. */
    static Stream<Arguments> mergeAvgCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (int arity : ARITIES) {
                for (DataType dtype : MERGE_AVG_DTYPES) {
                    out.add(Arguments.of(lane, arity, dtype));
                }
            }
        }
        return out.stream();
    }

    private interface MergeCaseRunner {
        void run(LaneUnderTest lane, int arity, DataType dtype, INDArray[] inputs, SameDiff sd, SDVariable[] vars);
    }

    /** Shared lane-forced-vs-native-oracle execution shell for the four merge ops -- only the
     *  native op invocation, the typed SameDiff op construction, and the op name differ per call
     *  site. Lane admission is decided by the live catalog verdict via {@link #assertCoverageContract},
     *  not a per-call-site predicate. */
    private void runMergeLaneCase(LaneUnderTest lane, int arity, DataType dtype, long seedOffset, long[] shape,
                                   DynamicCustomOp nativeOp, INDArray nativeOutput, String opName,
                                   Function<SDVariable[], SDVariable> graphBuilder) {
        lane.requireRunnable();
        INDArray[] inputs = buildMergeOperands(dtype, arity, seedOffset, shape);
        // Re-point the already-constructed native op at these inputs/outputs via inputArguments();
        // callers pass a fresh op already built from `inputs`, this just documents the dependency.
        nativeEagerExec(nativeOp, nativeOutput);

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                             | lane.proofDiagnosticCategories())) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            SDVariable[] vars = new SDVariable[arity];
            for (int i = 0; i < arity; i++) {
                vars[i] = sd.var("in" + i, inputs[i]);
            }
            SDVariable out = graphBuilder.apply(vars);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String context = lane + ":" + opName + ":arity=" + arity + ":" + dtype;
            Runnable restoreEnv = lane.applyEnvironment();
            // Pinned before the first, compiling call, by the verdict the contract holds the lane to.
            LaneUnderTest.LanePin pin = lane.pinForVerdict(sd, opName, dtype, context);
            try {
                for (int run = 0; run < 2; run++) {
                    Map<String, INDArray> result = pinnedRun(pin, sd, out.name(), opName, context);
                    assertBitExact(nativeOutput, result.get(out.name()), context + ":run=" + run);
                }
                assertCoverageContract(lane, opName, dtype, sd, out.name(), nativeOutput, context);
            } finally {
                pin.close();
                restoreEnv.run();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest(name = "{0}-mergemax-arity{1}-{2}")
    @MethodSource("mergeCases")
    void testMergeMaxLaneMatrix(LaneUnderTest lane, int arity, DataType dtype) {
        lane.requireRunnable();
        long[] shape = {3, 5};
        INDArray[] inputs = buildMergeOperands(dtype, arity, 1, shape);
        INDArray expected = Nd4j.create(dtype, shape);
        nativeEagerExec(new MergeMax(inputs), expected);
        runMergeLaneCase(lane, arity, dtype, 1, shape, new MergeMax(inputs), expected, "mergemax",
                vars -> new MergeMax(vars[0].getSameDiff(), vars).outputVariable());
    }

    @ParameterizedTest(name = "{0}-mergeadd-arity{1}-{2}")
    @MethodSource("mergeCases")
    void testMergeAddLaneMatrix(LaneUnderTest lane, int arity, DataType dtype) {
        lane.requireRunnable();
        long[] shape = {3, 5};
        INDArray[] inputs = buildMergeOperands(dtype, arity, 2, shape);
        INDArray expected = Nd4j.create(dtype, shape);
        nativeEagerExec(new MergeAddOp(inputs, null), expected);
        runMergeLaneCase(lane, arity, dtype, 2, shape, new MergeAddOp(inputs, null), expected, "mergeadd",
                vars -> new MergeAddOp(vars[0].getSameDiff(), vars).outputVariable());
    }

    @ParameterizedTest(name = "{0}-mergeavg-arity{1}-{2}")
    @MethodSource("mergeAvgCases")
    void testMergeAvgLaneMatrix(LaneUnderTest lane, int arity, DataType dtype) {
        lane.requireRunnable();
        long[] shape = {3, 5};
        INDArray[] inputs = buildMergeOperands(dtype, arity, 3, shape);
        INDArray expected = Nd4j.create(dtype, shape);
        nativeEagerExec(new MergeAvg(inputs), expected);
        runMergeLaneCase(lane, arity, dtype, 3, shape, new MergeAvg(inputs), expected, "mergeavg",
                vars -> new MergeAvg(vars[0].getSameDiff(), vars).outputVariable());
    }

    @ParameterizedTest(name = "{0}-mergemaxindex-arity{1}-{2}")
    @MethodSource("mergeCases")
    void testMergeMaxIndexLaneMatrix(LaneUnderTest lane, int arity, DataType dtype) {
        lane.requireRunnable();
        long[] shape = {3, 5};
        INDArray[] inputs = buildMergeOperands(dtype, arity, 4, shape);
        INDArray expected = Nd4j.create(DataType.INT64, shape);
        nativeEagerExec(new MergeMaxIndex(inputs, DataType.INT64), expected);
        runMergeLaneCase(lane, arity, dtype, 4, shape, new MergeMaxIndex(inputs, DataType.INT64), expected,
                "mergemaxindex", vars -> new MergeMaxIndex(vars[0].getSameDiff(), vars, DataType.INT64).outputVariable());
    }

    // ==================================================================
    // mergemax degenerate native cases (Defect 2's documented quirks, reproduced bit-exact)
    // ==================================================================

    static Stream<Arguments> mergeMaxDegenerateLanes() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            out.add(Arguments.of(lane));
        }
        return out.stream();
    }

    /** All inputs NaN at every position: the fold starts from input 0 (no synthetic
     *  seed) with the NaN-first max of ADR-0182 (the shared {@code sd::math::sd_mergeMaxWins<T>}
     *  oracle: {@code !isnan(acc) && (isnan(operand) || operand > acc)}), so input 0's NaN is
     *  never displaced. The result is NaN, not the old {@code -max<float>} wrap-around artifact. */
    @ParameterizedTest(name = "{0}-mergemax-allNaN")
    @MethodSource("mergeMaxDegenerateLanes")
    void mergeMaxAllNaNReturnsNaN(LaneUnderTest lane) {
        lane.requireRunnable();
        INDArray a = Nd4j.create(new float[]{Float.NaN, Float.NaN, Float.NaN});
        INDArray b = Nd4j.create(new float[]{Float.NaN, Float.NaN, Float.NaN});
        INDArray expected = Nd4j.create(DataType.FLOAT, 3);
        nativeEagerExec(new MergeMax(a, b), expected);
        for (float v : expected.dup('c').data().asFloat()) {
            assertTrue(Float.isNaN(v), "native mergemax of all-NaN inputs must be NaN, not a wrapped sentinel");
        }
        assertDspMatchesNative(lane, "mergemax", new SDVariable[0], new INDArray[]{a, b}, expected,
                vars -> new MergeMax(vars[0].getSameDiff(), vars).outputVariable());
    }

    /** HALF coverage for the all-NaN case above: {@code sd_isnan<T>} has a dedicated HALF
     *  specialization (templatemath.h), so this exercises a different physical NaN-detection
     *  path than FLOAT's all-NaN case while asserting the identical fold result (NaN). */
    @ParameterizedTest(name = "{0}-mergemax-allNaNHalf")
    @MethodSource("mergeMaxDegenerateLanes")
    void mergeMaxAllNaNHalfReturnsNaN(LaneUnderTest lane) {
        lane.requireRunnable();
        INDArray a = Nd4j.create(DataType.HALF, 3).assign(Double.NaN);
        INDArray b = Nd4j.create(DataType.HALF, 3).assign(Double.NaN);
        INDArray expected = Nd4j.create(DataType.HALF, 3);
        nativeEagerExec(new MergeMax(a, b), expected);
        for (float v : expected.dup('c').data().asFloat()) {
            assertTrue(Float.isNaN(v), "native mergemax of all-NaN HALF inputs must be NaN, not a wrapped sentinel");
        }
        assertDspMatchesNative(lane, "mergemax", new SDVariable[0], new INDArray[]{a, b}, expected,
                vars -> new MergeMax(vars[0].getSameDiff(), vars).outputVariable());
    }

    /** NaN appears in two of five operands, after a finite operand and before a larger one. Under
     *  ADR-0182's NaN-first rule the first NaN (operand 1) displaces the finite accumulator and is
     *  never displaced, so the result is operand 1's exact bits, not the finite maximum 4. Also
     *  exercises arity 5 for the degenerate family. */
    @ParameterizedTest(name = "{0}-mergemax-mixedNaN")
    @MethodSource("mergeMaxDegenerateLanes")
    void mergeMaxMixedNaNFirstNaNWins(LaneUnderTest lane) {
        lane.requireRunnable();
        INDArray[] inputs = {
                Nd4j.create(new float[]{0f}),
                Nd4j.create(new float[]{Float.NaN}),
                Nd4j.create(new float[]{2f}),
                Nd4j.create(new float[]{Float.NaN}),
                Nd4j.create(new float[]{4f}),
        };
        INDArray expected = Nd4j.create(DataType.FLOAT, 1);
        nativeEagerExec(new MergeMax(inputs), expected);
        assertEquals(Float.floatToRawIntBits(inputs[1].getFloat(0)), Float.floatToRawIntBits(expected.getFloat(0)),
                "native mergemax is NaN-first (ADR-0182): the first NaN operand wins with its exact bits");
        assertDspMatchesNative(lane, "mergemax", new SDVariable[0], inputs, expected,
                vars -> new MergeMax(vars[0].getSameDiff(), vars).outputVariable());
    }

    /** -0.0 then +0.0: {@code 0.0 > -0.0} is false under IEEE 754, so the first operand's exact
     *  bit pattern (negative zero) survives -- "on ties, the first operand wins" made concrete. */
    @ParameterizedTest(name = "{0}-mergemax-negZeroPosZeroTie")
    @MethodSource("mergeMaxDegenerateLanes")
    void mergeMaxNegZeroThenPosZeroKeepsNegZero(LaneUnderTest lane) {
        lane.requireRunnable();
        INDArray a = Nd4j.create(new float[]{-0.0f});
        INDArray b = Nd4j.create(new float[]{0.0f});
        INDArray expected = Nd4j.create(DataType.FLOAT, 1);
        nativeEagerExec(new MergeMax(a, b), expected);
        assertEquals(Float.floatToRawIntBits(-0.0f), Float.floatToRawIntBits(expected.getFloat(0)),
                "native mergemax(-0.0, 0.0) must keep the FIRST operand's sign bit (negative zero)");
        assertDspMatchesNative(lane, "mergemax", new SDVariable[0], new INDArray[]{a, b}, expected,
                vars -> new MergeMax(vars[0].getSameDiff(), vars).outputVariable());
    }

    /** All-zero UINT8 inputs: the fold starts from input 0 (the first operand's own
     *  value, {@code 0}) instead of seeding at {@code static_cast<uint8_t>(-DataTypeUtils::max<uint8_t>())
     *  == static_cast<uint8_t>(-255) == 1}. No later operand ({@code 0}) ever beats the running
     *  accumulator ({@code 0 > 0} is false), so the result is {@code 0} at every position --
     *  never the old wrapped-to-1 artifact. */
    @ParameterizedTest(name = "{0}-mergemax-allZeroUint8StaysZero")
    @MethodSource("mergeMaxDegenerateLanes")
    void mergeMaxAllZeroUint8StaysZero(LaneUnderTest lane) {
        lane.requireRunnable();
        INDArray a = Nd4j.zeros(DataType.UINT8, 3);
        INDArray b = Nd4j.zeros(DataType.UINT8, 3);
        INDArray expected = Nd4j.create(DataType.UINT8, 3);
        nativeEagerExec(new MergeMax(a, b), expected);
        for (long v : expected.dup('c').data().asLong()) {
            assertEquals(0L, v, "native mergemax of all-zero UINT8 inputs must stay 0, not wrap its old seed to 1");
        }
        assertDspMatchesNative(lane, "mergemax", new SDVariable[0], new INDArray[]{a, b}, expected,
                vars -> new MergeMax(vars[0].getSameDiff(), vars).outputVariable());
    }

    /** All-INT64_MIN inputs: the fold starts from input 0 ({@code Long.MIN_VALUE}
     *  itself) rather than seeding at {@code -DataTypeUtils::max<int64_t>() ==
     *  -9223372036854775807}, which used to be ONE GREATER (less negative) than {@code
     *  INT64_MIN == -9223372036854775808} due to two's-complement asymmetry. No later operand
     *  ({@code Long.MIN_VALUE}) ever beats the running accumulator, so the result is exactly
     *  {@code Long.MIN_VALUE} -- the asymmetric seed artifact is gone because there is no
     *  synthetic seed any more. */
    @ParameterizedTest(name = "{0}-mergemax-allInt64MinStaysInt64Min")
    @MethodSource("mergeMaxDegenerateLanes")
    void mergeMaxAllInt64MinStaysInt64Min(LaneUnderTest lane) {
        lane.requireRunnable();
        INDArray a = Nd4j.createFromArray(Long.MIN_VALUE);
        INDArray b = Nd4j.createFromArray(Long.MIN_VALUE);
        INDArray expected = Nd4j.create(DataType.INT64, 1);
        nativeEagerExec(new MergeMax(a, b), expected);
        assertEquals(Long.MIN_VALUE, expected.getLong(0),
                "native mergemax of all-INT64_MIN inputs must settle on INT64_MIN itself, not an asymmetric seed");
        assertDspMatchesNative(lane, "mergemax", new SDVariable[0], new INDArray[]{a, b}, expected,
                vars -> new MergeMax(vars[0].getSameDiff(), vars).outputVariable());
    }

    /** mergemaxindex uses the same ordered seed/GT fold as mergemax -- on a
     *  tie the first (lowest-index) operand must win, mirroring {@link
     *  #mergeMaxNegZeroThenPosZeroKeepsNegZero}. */
    @ParameterizedTest(name = "{0}-mergemaxindex-tieFirstWins")
    @MethodSource("mergeMaxDegenerateLanes")
    void mergeMaxIndexTieBreaksToFirstOperand(LaneUnderTest lane) {
        lane.requireRunnable();
        INDArray a = Nd4j.create(new float[]{5f});
        INDArray b = Nd4j.create(new float[]{5f});
        INDArray c = Nd4j.create(new float[]{5f});
        INDArray expected = Nd4j.create(DataType.INT64, 1);
        nativeEagerExec(new MergeMaxIndex(new INDArray[]{a, b, c}, DataType.INT64), expected);
        assertEquals(0L, expected.getLong(0), "native mergemaxindex on an exact 3-way tie must report index 0");
        assertDspMatchesNative(lane, "mergemaxindex", new SDVariable[0], new INDArray[]{a, b, c}, expected,
                vars -> new MergeMaxIndex(vars[0].getSameDiff(), vars, DataType.INT64).outputVariable());
    }

    /** HALF coverage for mergemax specifically, kept as a
     *  dedicated case rather than widening {@link #MERGE_DTYPES} for every merge op's full
     *  lane x arity matrix. */
    @ParameterizedTest(name = "{0}-mergemax-half")
    @MethodSource("mergeMaxDegenerateLanes")
    void mergeMaxHalfDtypeMatchesNative(LaneUnderTest lane) {
        lane.requireRunnable();
        INDArray[] inputs = buildMergeOperands(DataType.HALF, 3, 5, 3, 5);
        INDArray expected = Nd4j.create(DataType.HALF, 3, 5);
        nativeEagerExec(new MergeMax(inputs), expected);
        assertDspMatchesNative(lane, "mergemax", new SDVariable[0], inputs, expected,
                vars -> new MergeMax(vars[0].getSameDiff(), vars).outputVariable());
    }

    /** UINT64 coverage for mergemax specifically, same rationale as {@link
     *  #mergeMaxHalfDtypeMatchesNative}. */
    @ParameterizedTest(name = "{0}-mergemax-uint64")
    @MethodSource("mergeMaxDegenerateLanes")
    void mergeMaxUint64DtypeMatchesNative(LaneUnderTest lane) {
        lane.requireRunnable();
        INDArray[] inputs = buildMergeOperands(DataType.UINT64, 3, 6, 3, 5);
        INDArray expected = Nd4j.create(DataType.UINT64, 3, 5);
        nativeEagerExec(new MergeMax(inputs), expected);
        assertDspMatchesNative(lane, "mergemax", new SDVariable[0], inputs, expected,
                vars -> new MergeMax(vars[0].getSameDiff(), vars).outputVariable());
    }

    /** Shared DSP-vs-native-oracle tail used by every degenerate/single-case test above: builds
     *  the SameDiff graph from the already-computed native {@code expected}'s matching inputs,
     *  forces {@code lane}, runs twice (replay-stability), asserts bit-exact parity, and then
     *  dispatches to {@link #assertCoverageContract} -- which decides EMIT/SUPPLY/DECLINE from the
     *  live catalog for (opName, inputs[0].dataType()) rather than a hand-kept predicate. */
    private void assertDspMatchesNative(LaneUnderTest lane, String opName, SDVariable[] unused, INDArray[] inputs,
                                         INDArray expected,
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

            String context = lane + ":" + opName + ":degenerate";
            Runnable restoreEnv = lane.applyEnvironment();
            // Pinned before the first, compiling call, by the verdict the contract holds the lane to.
            LaneUnderTest.LanePin pin = lane.pinForVerdict(sd, opName, inputs[0].dataType(), context);
            try {
                for (int run = 0; run < 2; run++) {
                    Map<String, INDArray> result = pinnedRun(pin, sd, out.name(), opName, context);
                    assertBitExact(expected, result.get(out.name()), context + ":run=" + run);
                }
                assertCoverageContract(lane, opName, inputs[0].dataType(), sd, out.name(), expected, context);
            } finally {
                pin.close();
                restoreEnv.run();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
