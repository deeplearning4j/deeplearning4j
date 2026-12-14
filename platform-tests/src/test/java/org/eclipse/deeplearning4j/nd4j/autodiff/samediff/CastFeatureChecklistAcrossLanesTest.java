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

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.impl.transforms.bool.BooleanNot;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.opentest4j.TestAbortedException;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.function.Supplier;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Cast feature checklist across every registered compiled-graph lane (ADR-0141).
 *
 * <p>Iterates every {@link LaneUnderTest} constant that is {@link LaneUnderTest#available()} on
 * the active backend, crossed with a representative candidate matrix of cast dtype pairs. For
 * each (lane, pair), three construction forms of the cast node are exercised:
 * <ul>
 *   <li>{@link ArgForm#D_ARG} -- the modern spelling: a generic
 *       {@code new DynamicCustomOp("cast", sd, inputs, false)} with the destination dtype carried
 *       as a DArgument ({@code addDArgument});</li>
 *   <li>{@link ArgForm#I_ARG} -- the legacy spelling: {@code SDVariable.castTo(name, dtype)},
 *       which constructs {@code org.nd4j.linalg.api.ops.impl.transforms.dtype.Cast} directly.
 *       {@code Cast.addArgs()} always calls {@code addIArgument(...)}, never
 *       {@code addDArgument(...)} -- this is the IArg form, and it is also the exact path a
 *       TensorFlow-imported {@code "Cast"} op resolves to ({@code Cast.tensorflowName() ==
 *       "Cast"}; {@code Cast.opName() == "cast"} is the only native-registered op name --
 *       there is no separate native op literally named {@code "Cast"}). This form therefore
 *       covers both "destination dtype as an IArg" and "the legacy Cast op spelling" in one
 *       construction path, since they are the same path;</li>
 *   <li>{@link ArgForm#IDENTITY} -- only for pairs where {@code src == dst}: the same
 *       {@code castTo} construction as {@link ArgForm#I_ARG}, but {@code
 *       kernelspec::castProgram(srcType, srcType)} resolves to {@code CastStep::IDENTITY} rather
 *       than {@code NARROW} -- i.e. the lane performs no real narrowing computation, a pure
 *       forward. (The native {@code cast} op's own validation,
 *       {@code castTargetType}'s {@code REQUIRE_TRUE(... !integers.empty() || !types.empty())},
 *       forbids a literal zero-arg construction, so "absent" cannot mean no arg at all; it means
 *       the dtype argument is present but computationally inert.) {@link ArgForm#I_ARG} is
 *       skipped for {@code src == dst} pairs since it would be a byte-for-byte duplicate of this
 *       form.
 * </ul>
 *
 * <p>Every case's input is the full special-value sweep for the source dtype family (NaN,
 * +-inf, +-0, +-(2^31), +-(2^31-128), 2^63, int-range boundary neighbors for every narrower
 * integer width, f32 denormals, the f16 overflow boundary (65504/65520), and bf16 rounding-tie
 * values), packed into one vector so every special value is exercised in a single execution per
 * (lane, pair, form).
 *
 * <p>Disposition (EMIT vs SUPPLY) is probed from the compiled plan's own segment-compilation audit
 * (the same {@code "opName":"cast","wasCompiled":<bool>} text {@link LaneUnderTest}'s own
 * {@code assertCompiledInAnySegment} reads). The "cast" KernelSpec row is a body-less structural
 * category outside the native coverage registry's scope ({@code KernelLaneCoverage.cpp}'s
 * {@code isLaneCoverageScopedRow} matches only per-element ExprOp bodies, REDUCTION,
 * NORMALIZATION-with-expansion and MATMUL-with-expansion rows -- CAST matches none of those, so it
 * never emits a {@code COVERAGE} line for any lane, and {@code kernelspec::castProgram}'s
 * IDENTITY/NARROW resolution is not surfaced anywhere in {@code kernelSpecCatalogReport()}'s text
 * either), so neither registry source states a lane's disposition for it. Every lowering lane
 * therefore falls back to the observational pattern below
 * ({@code if (observed) assertEmittedInLane else assertSuppliedNative}), without asserting
 * independent facts about those lanes -- the raw-bit correctness check remains the real guarantee
 * for them.
 *
 * <p>{@link LaneUnderTest#ONEDNN_GRAPH} and {@link LaneUnderTest#OPENVINO} are delegation lanes
 * (ADR-0184) and have no supplied slot at all, so neither is held to EMIT-vs-SUPPLY: a cast is on the
 * lane's op list or declined, and the case is held to whichever the lane takes
 * ({@link #assertOneDnnCastOutcome}, {@link #assertOpenVinoCastOutcome}).
 *
 * <p>Every cast node is embedded between an exact, net-identity op immediately before and after it
 * ({@link #exactIdentityWrap}) so the compiled segment is never a bare single-op cast graph: a
 * 1-op graph may be natively supplied merely because it is not worth compiling, independent of
 * whether the lane could otherwise emit the cast, which would mask exactly the EMIT-vs-SUPPLY
 * regression this checklist exists to catch. Raw-bit equality against a native, helpers-off oracle
 * is always required, regardless of disposition, via a dtype-agnostic byte-buffer comparison (not
 * a float-widened one: a float round-trip can silently equate two different INT32/INT64 values
 * near 2^31, which is exactly the boundary this checklist must prove).
 *
 * <p>{@link LaneUnderTest#VULKAN} (and, by the same reasoning, {@link LaneUnderTest#TPU}) use
 * {@code DIAGNOSTICS_BACKEND_EVENT}: there is no per-op {@code wasCompiled} audit entry for that
 * strategy at all ({@code assertSuppliedNative}'s own javadoc: "callers must not invoke this for
 * that lane"), so the EMIT/SUPPLY probe is skipped for it and {@code assertEmittedInLane} is
 * called unconditionally. In practice neither lane is expected to report {@code available()} on
 * the {@code nd4j-native}/{@code nd4j-cuda-12.9} artifacts built here; this test only ever reads
 * Vulkan's lane state, never modifies its production files.
 */
@Tag("dsp")
class CastFeatureChecklistAcrossLanesTest {

    enum ArgForm { D_ARG, I_ARG, IDENTITY }

    static final class CastPair {
        final DataType src;
        final DataType dst;

        CastPair(DataType src, DataType dst) {
            this.src = src;
            this.dst = dst;
        }

        @Override
        public String toString() {
            return src + "->" + dst;
        }
    }

    /** Representative candidate matrix: common narrowing/widening pairs plus one IDENTITY row. */
    private static final CastPair[] CANDIDATE_PAIRS = {
            new CastPair(DataType.FLOAT, DataType.INT8),
            new CastPair(DataType.FLOAT, DataType.UINT8),
            new CastPair(DataType.FLOAT, DataType.INT16),
            new CastPair(DataType.FLOAT, DataType.UINT16),
            new CastPair(DataType.FLOAT, DataType.INT32),
            new CastPair(DataType.FLOAT, DataType.UINT32),
            new CastPair(DataType.FLOAT, DataType.INT64),
            new CastPair(DataType.FLOAT, DataType.UINT64),
            new CastPair(DataType.HALF, DataType.INT64),
            new CastPair(DataType.BFLOAT16, DataType.UINT64),
            // A DOUBLE into a 64-bit integer saturates on the double's own bits (buildDoubleInput's values sit beside
            // each bound, at the top of the 53-bit significand, and include NaNs with payloads, which convert to 0).
            new CastPair(DataType.DOUBLE, DataType.INT64),
            new CastPair(DataType.DOUBLE, DataType.UINT64),
            new CastPair(DataType.FLOAT, DataType.BOOL),
            new CastPair(DataType.FLOAT, DataType.HALF),
            new CastPair(DataType.FLOAT, DataType.BFLOAT16),
            new CastPair(DataType.FLOAT, DataType.DOUBLE),
            new CastPair(DataType.FLOAT, DataType.FLOAT),
            new CastPair(DataType.DOUBLE, DataType.FLOAT),
            new CastPair(DataType.HALF, DataType.FLOAT),
            new CastPair(DataType.BFLOAT16, DataType.FLOAT),
            new CastPair(DataType.INT64, DataType.FLOAT),
            new CastPair(DataType.INT64, DataType.INT32),
            // An integer of 32+ bits into BFLOAT16 rounds once (round to odd in FLOAT32 first): the seeded and
            // 2^b + 2^(b-8) + 1 values of buildIntSpecialValues are where rounding twice lands on the wrong value.
            new CastPair(DataType.INT64, DataType.BFLOAT16),
            new CastPair(DataType.UINT64, DataType.BFLOAT16),
            new CastPair(DataType.UINT64, DataType.FLOAT),
            new CastPair(DataType.INT64, DataType.HALF),
            new CastPair(DataType.INT32, DataType.INT8),
            new CastPair(DataType.INT32, DataType.UINT8),
    };

    private static final double[] FLOAT_SPECIAL_VALUES = buildFloatSpecialValues();
    private static final long[] INT_SPECIAL_VALUES = buildIntSpecialValues();
    private static final long[] DOUBLE_SPECIAL_BITS = buildDoubleSpecialBits();

    static Stream<Arguments> laneAndPairCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values()) {
            if (!lane.available()) {
                continue;
            }
            for (CastPair p : CANDIDATE_PAIRS) {
                out.add(Arguments.of(lane, p));
            }
        }
        return out.stream();
    }

    @AfterEach
    void tearDown() {
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("laneAndPairCases")
    void castRowChecklist(LaneUnderTest lane, CastPair pair) {
        lane.requireRunnable();

        INDArray input = pair.src == DataType.DOUBLE ? buildDoubleInput()
                : isFloatLike(pair.src) ? buildFloatInput(pair.src) : buildIntInput(pair.src);
        INDArray expected = runNativeOracleHelpersOff(pair, input);

        for (ArgForm form : ArgForm.values()) {
            if (form == ArgForm.IDENTITY && pair.src != pair.dst) {
                continue;
            }
            if (form == ArgForm.I_ARG && pair.src == pair.dst) {
                continue; // identical construction to IDENTITY for this pair; skip the duplicate
            }
            String ctx = lane + " " + pair + " form=" + form;
            if (lane == LaneUnderTest.ONEDNN_GRAPH) {
                assertOneDnnCastOutcome(pair, form, input, expected, ctx);
                continue;
            }
            if (lane == LaneUnderTest.OPENVINO) {
                assertOpenVinoCastOutcome(pair, form, input, expected, ctx);
                continue;
            }

            Built built = multiOpGraphFor(pair, form);
            SameDiff sd = built.sd;
            try (DspDiagnostics.Scope diagScope = DspDiagnostics.scope(lane.proofDiagnosticCategories())) {
                DspDiagnostics.clear();
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(lane.mode);

                Map<String, INDArray> inputs = Collections.singletonMap("x", input);
                INDArray actual = lane.executeInLane(sd,
                        () -> sd.output(inputs, built.outputName).get(built.outputName).dup('c'), ctx);

                assertRawBitEqual(ctx, expected, actual);

                DspHandle handle = sd.dsp();
                if (lane.strategy == LaneUnderTest.RanInLaneStrategy.DIAGNOSTICS_BACKEND_EVENT) {
                    // No per-op audit entry exists for this strategy at all; see class javadoc.
                    lane.assertEmittedInLane(handle, "cast", DspDiagnostics.getJsonReport(), ctx);
                } else {
                    boolean emittedObserved = probeWasCompiledTrue(handle, "cast");
                    if (emittedObserved) {
                        lane.assertEmittedInLane(handle, "cast", "", ctx);
                    } else {
                        lane.assertSuppliedNative(handle, "cast", ctx);
                    }
                }
            } finally {
                sd.close();
            }
        }
    }

    // ── Delegation lanes (ADR-0184): a cast is on the lane's op list or declined ───

    /** The element types oneDNN Graph's {@code TypeCast} schema holds (op_def.hpp, {@code DNNL_GRAPH_OP_SCHEMA(TypeCast)}). */
    private static final Set<DataType> ONEDNN_TYPECAST_TYPES =
            EnumSet.of(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16);

    /** The name oneDNN Graph's backend carries in a plan's priority list and segment pins. */
    private static final String ONEDNN_BACKEND = "OneDNN Graph";

    /** Calls a strict plan or an AUTO plan is given to compile, replay and reach its steady state. */
    private static final int ONEDNN_CALLS = DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS;

    /**
     * oneDNN Graph is a delegation lane (ADR-0184): its op list is what the library implements, and it supplies no
     * native slot in place of an op it lacks. A cast is therefore either on the lane's list or declined, and the
     * central dispatcher runs a declined one on another lane or natively; the strict
     * {@code GraphExecutionMode.ONEDNN} fails closed on a graph the lane does not lower completely. The case is held
     * to whichever outcome the lane takes:
     * <ul>
     *   <li>lowered: every output is a raw-bit copy of the native oracle, the cast is compiled, and the segment
     *   carrying it is owned by the lane;</li>
     *   <li>declined: the strict plan fails with a lowering error, and under AUTO the same graph returns the native
     *   oracle's bytes with no segment of the lane carrying a compiled cast.</li>
     * </ul>
     * The library's own schema decides one side independently of the lane's tables: {@code TypeCast} takes f32, bf16
     * and f16 only (op_def.hpp), so a pair with any other type on either side has no vendor op and must be declined.
     * For the pairs inside that set the lane's measured conversion facts decide (a bf16/f16 widening drops the sign of
     * a zero, a narrowing into bf16/f16 is admitted only where the probe measured it exact), and the case asserts
     * consistency only.
     */
    private static void assertOneDnnCastOutcome(CastPair pair, ArgForm form, INDArray input, INDArray expected,
                                                String ctx) {
        LaneUnderTest lane = LaneUnderTest.ONEDNN_GRAPH;
        boolean typeCastHoldsPair = ONEDNN_TYPECAST_TYPES.contains(pair.src) && ONEDNN_TYPECAST_TYPES.contains(pair.dst);
        Map<String, INDArray> inputs = Collections.singletonMap("x", input);

        RuntimeException refusal = null;
        Built strict = multiOpGraphFor(pair, form);
        try {
            strict.sd.setDspAutoCompileEnabled(true);
            strict.sd.setDspNativeAutoCompileEnabled(true);
            strict.sd.setGraphExecutionMode(lane.mode);
            INDArray lowered = null;
            try {
                // Intentionally probes strict GraphExecutionMode.ONEDNN on both TypeCast and non-TypeCast pairs:
                // run directly rather than through LaneUnderTest.executeInLane, whose LanePin treats a forced
                // lane's fail-closed lowering refusal as an AssertionError ("although its census admits the cell").
                strict.sd.output(inputs, strict.outputName).get(strict.outputName).close();
                lowered = DspPlanCompilation.executeUntilLaneExecuted(strict.sd.dsp(),
                        () -> strict.sd.output(inputs, strict.outputName).get(strict.outputName).dup('c'), ctx);
            } catch (TestAbortedException aborted) {
                throw aborted;
            } catch (RuntimeException failure) {
                refusal = failure;
            }
            if (refusal == null) {
                assertTrue(typeCastHoldsPair, ctx + ": strict ONEDNN lowered a cast over a type oneDNN Graph's TypeCast "
                        + "schema (f32, bf16, f16 only) cannot hold, which no vendor op can be");
                assertRawBitEqual(ctx + " (lowered by the lane)", expected, lowered);
                DspHandle handle = strict.sd.dsp();
                lane.assertEmittedInLane(handle, "cast", "", ctx);
                lane.assertOpSegmentCompiledByLane(handle, "cast", ctx);
                return;
            }
        } finally {
            strict.sd.close();
        }
        String message = failureMessage(refusal);
        assertTrue(message.contains("lower") || message.contains("compile") || message.contains("admit"),
                ctx + ": a graph the lane does not lower must fail closed with a lowering error, not an unrelated one: "
                        + message);
        assertRunsOutsideOneDnn(pair, form, inputs, expected, !typeCastHoldsPair, ctx);
    }

    /**
     * AUTO with the lane preferred: the central dispatcher runs what the lane declined on another lane or natively,
     * and every call's output is a raw-bit copy of the native oracle. {@code castHasNoVendorOp} (the schema decides
     * the pair): no segment the lane owns may carry a compiled cast.
     */
    private static void assertRunsOutsideOneDnn(CastPair pair, ArgForm form, Map<String, INDArray> inputs,
                                                INDArray expected, boolean castHasNoVendorOp, String ctx) {
        LaneUnderTest lane = LaneUnderTest.ONEDNN_GRAPH;
        Built auto = multiOpGraphFor(pair, form);
        try {
            auto.sd.setDspAutoCompileEnabled(true);
            auto.sd.setDspNativeAutoCompileEnabled(true);
            auto.sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            for (int call = 0; call < ONEDNN_CALLS; ++call) {
                INDArray actual = auto.sd.output(inputs, auto.outputName).get(auto.outputName).dup('c');
                assertRawBitEqual(ctx + " (AUTO call " + call + ")", expected, actual);
                if (call == 0) auto.sd.dsp().setBackendPriority(ONEDNN_BACKEND);
            }
            if (!castHasNoVendorOp) return;
            DspHandle handle = auto.sd.dsp();
            Pattern compiledCast = Pattern.compile("\"opName\":\"cast\",\"wasCompiled\":true");
            for (int segment = 0; segment < handle.numSegments(); ++segment) {
                if (!lane.ownsCompiledSegment(handle.segmentCompiledBackend(segment))) continue;
                String audit = handle.segmentCompilationAudit(segment);
                assertFalse(audit != null && compiledCast.matcher(audit).find(),
                        ctx + ": oneDNN Graph has no TypeCast over this pair, so the lane's segment " + segment
                                + " must not carry a compiled cast: " + audit);
            }
        } finally {
            auto.sd.close();
        }
    }

    /** The messages of {@code failure} and every cause, lowercased, for the fail-closed message guard. */
    private static String failureMessage(Throwable failure) {
        StringBuilder message = new StringBuilder();
        for (Throwable current = failure; current != null; current = current.getCause()) {
            if (current.getMessage() != null) message.append(current.getMessage()).append(' ');
        }
        return message.toString().toLowerCase();
    }

    /**
     * The destinations of a FLOAT source whose conversion the lane's cast program states exactly
     * ({@code kernelspec::castProgram} resolves it to a NARROW program lowered through {@code ovCastStorage}); the same
     * pairs {@code DspOpenVinoCastSegmentPerfGateTest} holds to a compiled cast. FLOAT itself is the IDENTITY form.
     */
    private static final Set<DataType> OPENVINO_FLOAT_SOURCE_DESTINATIONS = EnumSet.of(
            DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16, DataType.INT32, DataType.UINT32,
            DataType.BOOL, DataType.HALF, DataType.BFLOAT16, DataType.FLOAT);

    /** Calls a plan is given to compile, reach its steady state and replay. */
    private static final int OPENVINO_CALLS = DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS;

    /**
     * OpenVINO is a delegation lane (ADR-0184): its opset is the vendor op list and it supplies no native slot in place
     * of an op it lacks. A cast is either on the list or declined, and the central dispatcher runs a declined one on
     * another lane or natively. Every call returns the native oracle's bytes whichever way the lane decides, and two
     * facts hold independently of the lane's decision:
     * <ul>
     *   <li>a cast whose census cell, keyed (src, dst), declines it is not taken, alone or between identity ops: the
     *   lane's admission, not a static type list, states which pairs it computes exactly (8-byte pairs included,
     *   which it moves as two i32 words and computes on 16-bit limbs);</li>
     *   <li>a cast from FLOAT to a destination in {@link #OPENVINO_FLOAT_SOURCE_DESTINATIONS} is one its cast program
     *   states exactly, so the lane takes it and a decline is a feature gap, not an outcome.</li>
     * </ul>
     * The cast alone is read first: a segment pin answers capability only (the profitability floors do not apply), so
     * that is the lane's decision for the cast itself. The same cast between two exact identity ops
     * ({@link #exactIdentityWrap}) follows, where the one range holding all three is admitted or refused whole.
     */
    private static void assertOpenVinoCastOutcome(CastPair pair, ArgForm form, INDArray input, INDArray expected,
                                                  String ctx) {
        boolean statedExact = pair.src == DataType.FLOAT && OPENVINO_FLOAT_SOURCE_DESTINATIONS.contains(pair.dst);
        boolean bareTaken = openVinoRunTakesCast(graphFor(pair, form), pair, false, input, expected,
                ctx + " [cast alone]");
        if (statedExact) {
            assertTrue(bareTaken, ctx + ": OpenVINO declined a cast its cast program states exactly");
        }
        String castVerdict = LaneUnderTest.OPENVINO.coverageVerdict(CAST_ROW, pair.src, pair.dst);
        if ("DECLINE".equals(castVerdict)) {
            assertFalse(bareTaken, ctx + ": OpenVINO took a cast whose census cell "
                    + LaneUnderTest.coverageKeyToken(pair.src, pair.dst) + " declines it ("
                    + LaneUnderTest.OPENVINO.coverageCause(CAST_ROW, pair.src, pair.dst) + ")");
        }
        boolean wrappedTaken = openVinoRunTakesCast(multiOpGraphFor(pair, form), pair, true, input, expected,
                ctx + " [cast between identity ops]");
        if ("DECLINE".equals(castVerdict)) {
            assertFalse(wrappedTaken, ctx + ": OpenVINO took a range holding a cast whose census cell "
                    + LaneUnderTest.coverageKeyToken(pair.src, pair.dst) + " declines it");
        }
    }

    /** The KernelSpec row a cast slot resolves to; its census cells are keyed (dtype, target). */
    private static final String CAST_ROW = "cast";

    /**
     * One census cell a graph of this test holds: {@code row} reading {@code dtype}, and for a keyed row the type
     * {@code output} it writes ({@link LaneUnderTest#callVerdict}), null for every other row.
     */
    private static final class CensusMember {
        final String row;
        final DataType dtype;
        final DataType output;

        CensusMember(String row, DataType dtype, DataType output) {
            this.row = row;
            this.dtype = dtype;
            this.output = output;
        }

        @Override
        public String toString() {
            return row + " " + LaneUnderTest.callToken(row, dtype, output);
        }
    }

    /** The KernelSpec row (by name or alias) of the op {@link #exactIdentityWrap} builds at {@code dtype}. */
    private static String identityWrapRow(DataType dtype) {
        if (dtype == DataType.BOOL) return "boolean_not";
        if (dtype == DataType.UINT8 || dtype == DataType.UINT16 || dtype == DataType.UINT32) return "abs";
        return "neg";
    }

    /** The census cells of {@link #graphFor} ({@code wrapped} false) or {@link #multiOpGraphFor} ({@code wrapped}). */
    private static List<CensusMember> censusMembers(CastPair pair, boolean wrapped) {
        List<CensusMember> members = new ArrayList<>();
        if (wrapped) members.add(new CensusMember(identityWrapRow(pair.src), pair.src, null));
        members.add(new CensusMember(CAST_ROW, pair.src, pair.dst));
        if (wrapped) members.add(new CensusMember(identityWrapRow(pair.dst), pair.dst, null));
        return members;
    }

    /**
     * One graph under OpenVINO, pinned before its first, compiling call ({@link LaneUnderTest#pinBeforeFirstCompile}),
     * so no other backend's admission runs on, or decides, the case: EXCLUSIVE when the census admits every member,
     * where a decline fails closed naming its rule; PREFERRED on the first member the census declines
     * ({@link LaneUnderTest#preferCallBeforeFirstCompile}), whose decline runs native. The graph then runs until the
     * lane executed (every segment admitted), or keeps running where it is admitted (a pin refused).
     * {@code true} when the lane took every segment, with the cast compiled in a segment it owns; {@code false} when
     * it declined a member the census declines, the refusal being the plan's admission refusal and never a
     * profitability one, and no segment the lane owns carrying a compiled cast. The output is the native oracle's
     * bytes either way.
     */
    private static boolean openVinoRunTakesCast(Built built, CastPair pair, boolean wrapped, INDArray input,
                                                INDArray expected, String ctx) {
        LaneUnderTest lane = LaneUnderTest.OPENVINO;
        Map<String, INDArray> inputs = Collections.singletonMap("x", input);
        SameDiff sd = built.sd;
        List<CensusMember> members = censusMembers(pair, wrapped);
        CensusMember declinedMember = null;
        for (CensusMember member : members) {
            if ("DECLINE".equals(lane.callVerdict(member.row, member.dtype, member.output))) {
                declinedMember = member;
                break;
            }
        }
        LaneUnderTest.LanePin pin = null;
        try {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(lane.mode);
            pin = declinedMember == null ? lane.pinBeforeFirstCompile(sd, ctx)
                    : lane.preferCallBeforeFirstCompile(sd, declinedMember.row, declinedMember.dtype,
                            declinedMember.output, ctx);
            Supplier<INDArray> call = () -> sd.output(inputs, built.outputName).get(built.outputName).dup('c');
            INDArray compiled;
            try {
                compiled = call.get();
            } catch (RuntimeException refused) {
                // Under the EXCLUSIVE pin a slot the lane does not take fails the plan naming its rule: a decline on
                // an admitted cell, a defect. attributed() names a wrapper op's red as the harness op's.
                throw pin.attributed(refused, LaneUnderTest.declarableRoutingKey(CAST_ROW), ctx);
            }
            assertRawBitEqual(ctx + " (compiling call)", expected, compiled);
            DspHandle handle = sd.dsp();
            List<String> declines = lane.selectForPlan(handle, ctx);
            if (declines.isEmpty()) {
                assertRawBitEqual(ctx + " (lowered by the lane)", expected,
                        DspPlanCompilation.executeUntilLaneExecuted(handle, call, ctx));
                lane.assertEmittedInLane(handle, "cast", "", ctx);
                lane.assertOpSegmentCompiledByLane(handle, "cast", ctx);
                return true;
            }
            assertTrue(declinedMember != null, ctx + ": OpenVINO declined a graph whose every census cell " + members
                    + " it admits: " + declines);
            String cause = lane.declineCallRoutingCause(declinedMember.row, declinedMember.dtype,
                    declinedMember.output, declines, ctx);
            for (String decline : declines) {
                assertTrue(decline.contains("does not admit the segment"),
                        ctx + ": the pin was refused for a reason other than admission (census " + declinedMember
                                + ": " + cause + "): " + decline);
                assertFalse(decline.contains("not worth compiling"),
                        ctx + ": a pinned segment declined on profitability: " + decline);
            }
            for (int callIndex = 0; callIndex < OPENVINO_CALLS; ++callIndex) {
                assertRawBitEqual(ctx + " (declined, call " + callIndex + ")", expected, call.get());
            }
            Pattern compiledCast = Pattern.compile("\"opName\":\"cast\",\"wasCompiled\":true");
            for (int segment = 0; segment < handle.numSegments(); ++segment) {
                if (!lane.ownsCompiledSegment(handle.segmentCompiledBackend(segment))) continue;
                String audit = handle.segmentCompilationAudit(segment);
                assertFalse(audit != null && compiledCast.matcher(audit).find(),
                        ctx + ": OpenVINO declined the range, yet the segment " + segment
                                + " it owns carries a compiled cast: " + audit);
            }
            return false;
        } finally {
            if (pin != null) pin.close();
            sd.close();
        }
    }

    // ── Graph construction ──────────────────────────────────────────────────

    private static final class Built {
        final SameDiff sd;
        final String outputName;

        Built(SameDiff sd, String outputName) {
            this.sd = sd;
            this.outputName = outputName;
        }
    }

    private static Built graphFor(CastPair pair, ArgForm form) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", pair.src, -1);
        SDVariable out = buildCastNode(sd, x, pair.dst, form);
        sd.setOutputs(out.name());
        return new Built(sd, out.name());
    }

    /**
     * Same construction as {@link #graphFor}, but with the cast embedded between an exact,
     * net-identity op immediately before and after it (see class javadoc): a graph consisting of
     * only a cast may be natively SUPPLIED merely because a 1-op segment is not worth compiling,
     * independent of whether the lane could otherwise EMIT it. Both wrapping ops net to the
     * identity exactly (double negation; a true identity over the unsigned domain; double boolean
     * negation), so {@link #runNativeOracleHelpersOff}'s existing single-op, helpers-off oracle
     * (computed against the bare cast via {@link #graphFor}) remains the correct expected value
     * without any change -- only this method's own executed graph becomes multi-op.
     */
    private static Built multiOpGraphFor(CastPair pair, ArgForm form) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", pair.src, -1);
        SDVariable pre = exactIdentityWrap(sd, x, pair.src);
        SDVariable out = buildCastNode(sd, pre, pair.dst, form);
        SDVariable post = exactIdentityWrap(sd, out, pair.dst);
        sd.setOutputs(post.name());
        return new Built(sd, post.name());
    }

    /**
     * An exact, net-identity wrapper usable as the anchor op immediately before/after a cast node.
     * {@code pair.src} is always a signed/float dtype across every {@link #CANDIDATE_PAIRS} entry,
     * so {@code neg(neg(x))} covers every pre-cast call site: double negation is a raw-bit-exact
     * involution, including for a NaN's sign bit, +-0.0, and INT32_MIN/INT64_MIN's self-inverse
     * two's-complement wraparound (two's-complement negation of MIN is MIN itself, so double
     * negation returns MIN unchanged). The cast's *output* dtype additionally spans BOOL and the
     * unsigned widths, so the post-cast call site needs two more cases: double boolean negation
     * for BOOL (an exact involution on the boolean domain), and {@code abs} for
     * UINT8/UINT16/UINT32 (a true mathematical identity there, never merely a raw-bit coincidence,
     * since no unsigned value is ever negative).
     */
    private static SDVariable exactIdentityWrap(SameDiff sd, SDVariable v, DataType dtype) {
        if (dtype == DataType.BOOL) {
            SDVariable once = new BooleanNot(sd, v).outputVariable();
            return new BooleanNot(sd, once).outputVariable();
        }
        if (dtype == DataType.UINT8 || dtype == DataType.UINT16 || dtype == DataType.UINT32) {
            return sd.math().abs(v);
        }
        return sd.math().neg(sd.math().neg(v));
    }

    private static SDVariable buildCastNode(SameDiff sd, SDVariable x, DataType dst, ArgForm form) {
        switch (form) {
            case D_ARG: {
                DynamicCustomOp op = new DynamicCustomOp("cast", sd, new SDVariable[]{x}, false);
                op.addDArgument(dst);
                return op.outputVariables()[0];
            }
            case I_ARG:
            case IDENTITY:
                return x.castTo("out", dst);
            default:
                throw new IllegalArgumentException(form.toString());
        }
    }

    // ── Input construction ───────────────────────────────────────────────────

    private static boolean isFloatLike(DataType dt) {
        return dt == DataType.FLOAT || dt == DataType.DOUBLE || dt == DataType.HALF || dt == DataType.BFLOAT16;
    }

    private static INDArray buildFloatInput(DataType srcDtype) {
        INDArray wide = Nd4j.createFromArray(FLOAT_SPECIAL_VALUES.clone());
        return wide.castTo(srcDtype);
    }

    /**
     * A DOUBLE source's values: every {@link #FLOAT_SPECIAL_VALUES} entry plus {@link #DOUBLE_SPECIAL_BITS}, seeded as
     * their LONG bit patterns and reinterpreted ({@link BitCast}), never through a {@code double[]}, whose NaN payloads
     * the JVM need not keep. The seeded array's bits are read back (BitCast to LONG; {@code DataBuffer.asBytes}
     * canonicalizes NaN through {@code writeDouble}, so it cannot check them) and must equal the intended patterns: a
     * difference is a harness defect and fails the case, never skips it.
     */
    private static INDArray buildDoubleInput() {
        long[] bits = new long[FLOAT_SPECIAL_VALUES.length + DOUBLE_SPECIAL_BITS.length];
        for (int i = 0; i < FLOAT_SPECIAL_VALUES.length; i++) {
            bits[i] = Double.doubleToRawLongBits(FLOAT_SPECIAL_VALUES[i]);
        }
        System.arraycopy(DOUBLE_SPECIAL_BITS, 0, bits, FLOAT_SPECIAL_VALUES.length, DOUBLE_SPECIAL_BITS.length);
        INDArray seeded = Nd4j.exec(new BitCast(Nd4j.createFromArray(bits), DataType.DOUBLE))[0];
        assertEquals(DataType.DOUBLE, seeded.dataType(), "harness defect: the BitCast seed is not DOUBLE");
        long[] readBack = Nd4j.exec(new BitCast(seeded, DataType.LONG))[0].toLongVector();
        assertArrayEquals(bits, readBack,
                "harness defect: the DOUBLE input's bits differ from the seeded LONG patterns");
        return seeded;
    }

    private static INDArray buildIntInput(DataType srcDtype) {
        INDArray wide = Nd4j.createFromArray(INT_SPECIAL_VALUES.clone());
        return srcDtype == DataType.LONG ? wide : wide.castTo(srcDtype);
    }

    private static double[] buildFloatSpecialValues() {
        List<Double> v = new ArrayList<>();
        v.add(0.0);
        v.add(-0.0);
        v.add(Double.NaN);
        v.add(Double.POSITIVE_INFINITY);
        v.add(Double.NEGATIVE_INFINITY);
        // +-(2^31) and +-(2^31 - 128)
        v.add(2147483648.0);
        v.add(-2147483648.0);
        v.add(2147483648.0 - 128.0);
        v.add(-(2147483648.0 - 128.0));
        // 2^63
        v.add(9223372036854775808.0);
        v.add(-9223372036854775808.0);
        // int8 boundary neighbors [-128,127]
        v.add(127.0);
        v.add(128.0);
        v.add(-128.0);
        v.add(-129.0);
        // uint8 boundary neighbors [0,255]
        v.add(255.0);
        v.add(256.0);
        v.add(-1.0);
        // int16 boundary neighbors [-32768,32767]
        v.add(32767.0);
        v.add(32768.0);
        v.add(-32768.0);
        v.add(-32769.0);
        // uint16 boundary neighbors [0,65535]
        v.add(65535.0);
        v.add(65536.0);
        // uint32 boundary neighbor [0, 2^32-1]
        v.add(4294967295.0);
        v.add(4294967296.0);
        // f32 denormals
        v.add((double) Float.MIN_VALUE);
        v.add((double) -Float.MIN_VALUE);
        // f16 overflow boundary: max finite half is 65504; 65520 rounds beyond it under RNE
        v.add(65504.0);
        v.add(65520.0);
        v.add(-65520.0);
        // bf16 rounding ties: bf16 has 7 explicit mantissa bits, so at 2^8 the ULP is 2 and
        // 257 sits exactly halfway between the two representable bf16 values 256 and 258
        v.add(257.0);
        v.add(-257.0);
        // generic rounding/sign stress values
        v.add(1.0);
        v.add(-1.0);
        v.add(0.5);
        v.add(-0.5);
        v.add(3.5);
        v.add(-3.5);
        v.add(12345.0);
        // 64-bit integer saturation edges: +-2^64, the largest FLOAT32 below 2^63 and below 2^64, the FLOAT32 just
        // below -2^63, and non-integral values whose truncation is the whole conversion
        v.add(18446744073709551616.0);
        v.add(-18446744073709551616.0);
        v.add(9223371487098961920.0);
        v.add(18446742974197923840.0);
        v.add(-9223373136366403584.0);
        v.add(8388607.5);
        v.add(-8388607.5);
        v.add(0.99);
        v.add(-0.99);
        // Seeded FLOAT32-exact values at every exponent from 2^-2 to 2^66, so a 64-bit target's truncation lands in
        // every 16-bit limb and the saturation bounds are crossed from both sides
        Random random = new Random(0x5EEDL);
        for (int i = 0; i < 48; i++) {
            int exponent = -2 + random.nextInt(69);
            double mantissa = 1.0 + random.nextInt(1 << 23) / (double) (1 << 23);
            double value = Math.scalb(mantissa, exponent);
            v.add(random.nextBoolean() ? value : -value);
        }
        double[] out = new double[v.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = v.get(i);
        }
        return out;
    }

    /**
     * DOUBLE bit patterns a 64-bit integer destination needs beyond {@link #FLOAT_SPECIAL_VALUES}: the doubles beside
     * each saturation bound, values whose fraction the truncation drops at the top of the 53-bit significand,
     * subnormals, NaNs of either sign with distinct payloads (NaN converts to 0 whatever its payload), and seeded
     * doubles with full 53-bit significands at every exponent from 2^-2 to 2^66, so every shift count and limb is
     * reached and the bounds are crossed from both sides.
     */
    private static long[] buildDoubleSpecialBits() {
        double twoTo63 = 9223372036854775808.0;
        double twoTo64 = 18446744073709551616.0;
        double[] values = {
                twoTo63, -twoTo63,
                Math.nextDown(twoTo63), -Math.nextDown(twoTo63),    // 2^63 - 2^10: INT64's largest double
                Math.nextDown(-twoTo63),                            // -(2^63 + 2^11): just below INT64_MIN
                twoTo64, Math.nextDown(twoTo64), -Math.nextDown(twoTo64), // 2^64 - 2^11: UINT64's largest double
                4503599627370495.5, -4503599627370495.5,            // +-(2^52 - 0.5)
                2251799813685248.5, -2251799813685248.5,            // +-(2^51 + 0.5)
                4503599627370497.0, -4503599627370497.0,            // +-(2^52 + 1)
                9007199254740991.0, -9007199254740991.0,            // +-(2^53 - 1)
                Double.MIN_VALUE, -Double.MIN_VALUE,                // the smallest subnormal
                Math.nextDown(Double.MIN_NORMAL), -Math.nextDown(Double.MIN_NORMAL), // the largest subnormal
                Double.MIN_NORMAL, -Double.MIN_NORMAL,
                0.99, -0.99, Math.nextDown(1.0), -Math.nextDown(1.0),
                Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.MAX_VALUE, -Double.MAX_VALUE,
        };
        List<Long> v = new ArrayList<>();
        for (double value : values) {
            v.add(Double.doubleToRawLongBits(value));
        }
        // NaNs with payloads: a signalling +NaN and a quiet -NaN
        v.add(0x7FF0000000000001L);
        v.add(0xFFF8000000000002L);
        Random random = new Random(0xD0B1EL);
        for (int i = 0; i < 48; i++) {
            long exponentField = 1023L - 2 + random.nextInt(69);
            long fraction = random.nextLong() & 0x000FFFFFFFFFFFFFL;
            long sign = random.nextBoolean() ? Long.MIN_VALUE : 0L;
            v.add(sign | (exponentField << 52) | fraction);
        }
        long[] out = new long[v.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = v.get(i);
        }
        return out;
    }

    private static long[] buildIntSpecialValues() {
        List<Long> v = new ArrayList<>(Arrays.asList(
                0L, 1L, -1L,
                Long.MAX_VALUE, Long.MIN_VALUE,
                (long) Integer.MAX_VALUE, (long) Integer.MIN_VALUE,
                (1L << 31) - 1, -(1L << 31), (1L << 31), -(1L << 31) - 1,
                127L, 128L, -128L, -129L,
                255L, 256L,
                32767L, 32768L, -32768L, -32769L,
                65535L, 65536L,
                4294967295L, 4294967296L,
                1L << 62, -(1L << 62) - 1, Long.MAX_VALUE - 1, Long.MIN_VALUE + 1));
        // 2^b + 2^(b-8) + 1: FLOAT32 rounds it to 2^b + 2^(b-8), a BFLOAT16 tie that rounds to even (2^b), while the
        // value's nearest BFLOAT16 is 2^b + 2^(b-7); a BFLOAT16 narrowing must round once
        for (int b : new int[]{24, 32, 33, 40, 47, 55, 62}) {
            long tie = (1L << b) + (1L << (b - 8)) + 1;
            v.add(tie);
            v.add(-tie);
        }
        // Seeded values of every bit length, both signs (the arithmetic shift keeps the sign)
        Random random = new Random(0x64B175L);
        for (int i = 0; i < 48; i++) {
            v.add(random.nextLong() >> random.nextInt(63));
        }
        long[] out = new long[v.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = v.get(i);
        }
        return out;
    }

    // ── Execution helpers ───────────────────────────────────────────────────

    private static INDArray runNativeOracleHelpersOff(CastPair pair, INDArray input) {
        ArgForm oracleForm = pair.src == pair.dst ? ArgForm.IDENTITY : ArgForm.I_ARG;
        Built built = graphFor(pair, oracleForm);
        SameDiff sd = built.sd;
        Environment env = Nd4j.getEnvironment();
        boolean previouslyAllowed = env.helpersAllowed();
        env.allowHelpers(false);
        sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            return sd.output(Collections.singletonMap("x", input), built.outputName)
                    .get(built.outputName).dup('c');
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(true);
            env.allowHelpers(previouslyAllowed);
            sd.close();
        }
    }

    private static boolean probeWasCompiledTrue(DspHandle handle, String opName) {
        if (handle.numSegments() == 0) {
            return false;
        }
        Pattern mapped = Pattern.compile("\"opName\":\"" + Pattern.quote(opName) + "\",\"wasCompiled\":true");
        for (int i = 0; i < handle.numSegments(); i++) {
            String audit = handle.segmentCompilationAudit(i);
            if (audit != null && mapped.matcher(audit).find()) {
                return true;
            }
        }
        return false;
    }

    // ── Assertions ────────────────────────────────────────────────────────

    /** Raw-bit comparison, never a float-widened one, which can silently equate two different
     *  INT32/INT64 values near magnitude boundaries (e.g. 2^31) that this checklist exists
     *  specifically to distinguish. An integer or BOOL destination compares its underlying bytes. A
     *  float destination compares each element's stored word
     *  ({@link KernelCatalogComparison#storageWords}) under the parity oracle on words: a
     *  float-to-float cast is VALUE_COMPUTE (ADR-0154 Rule 1 and the 2026-11-28 cast ruling), so a NaN
     *  converts to a NaN of any payload and sign, and every other word is exact. A float-to-integer
     *  cast's NaN / Inf result is an integer and stays exact. */
    private static void assertRawBitEqual(String context, INDArray expected, INDArray actual) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype mismatch");
        assertTrue(expected.equalShapes(actual), context + ": shape mismatch expected="
                + Arrays.toString(expected.shape()) + " actual=" + Arrays.toString(actual.shape()));
        final DataType type = expected.dataType();
        if (type.isFPType()) {
            final long[] e = KernelCatalogComparison.storageWords(expected);
            final long[] a = KernelCatalogComparison.storageWords(actual);
            for (int i = 0; i < e.length; i++) {
                if (!KernelCatalogComparison.storageWordsAgree(type, e[i], a[i])) {
                    fail(context + ": raw-bit mismatch at [" + i + "]: expected word 0x" + Long.toHexString(e[i])
                            + " actual word 0x" + Long.toHexString(a[i]) + " (expected words=" + Arrays.toString(e)
                            + " actual words=" + Arrays.toString(a) + ")");
                }
            }
            return;
        }
        byte[] e = expected.dup('c').data().asBytes();
        byte[] a = actual.dup('c').data().asBytes();
        if (!Arrays.equals(e, a)) {
            fail(context + ": raw-bit mismatch. expected bytes=" + Arrays.toString(e)
                    + " actual bytes=" + Arrays.toString(a));
        }
    }
}
