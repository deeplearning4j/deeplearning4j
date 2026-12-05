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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.function.Function;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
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
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.contract.OpSignature;
import org.nd4j.linalg.api.ops.custom.Tri;
import org.nd4j.linalg.api.ops.impl.shape.Eye;
import org.nd4j.linalg.factory.Nd4j;

/**
 * Zero-input generator rows (ADR-0184 addendum 2026-11-26): {@code tri} and the iArg-only {@code eye} call take no
 * tensor, so output 0's dtype keys their variants.
 *
 * <p>Each case asserts row selection, not values alone:
 * <ul>
 *   <li>the KernelSpec row: {@code tri} is a zero-input CONSTANT_GENERATION body row whose signatures type no input,
 *       state their output ({@code ANY_IN_MASK}) and together cover every output type native's DECLARE_TYPES admits
 *       (ALL_FLOATS, ALL_INTS);</li>
 *   <li>native against the triangle {@code c <= r + k}, worked out here, at diagonals inside and beyond int32
 *       ({@code k = +-(2^31 + 5)}: a diagonal narrowed to int would wrap to {@code -+(2^31 - 5)} and fill the
 *       opposite of the answer);</li>
 *   <li>the reference lane ({@code evaluateOpOnReferenceLane}: an empty verdict means both presentations served the
 *       row and agreed), bit for bit against native;</li>
 *   <li>every compiling lane whose central coverage census admits the cell, on the zero-input SameDiff call: the
 *       lane compiles the op's segment ({@code assertOpSegmentCompiledByLane}) and matches native bit for bit. A lane
 *       the artifact does not build, or whose census does not admit the cell, is skipped with its cause.</li>
 * </ul>
 * Run on both nd4j-native and nd4j-cuda-12.9 ({@code -Dbackend.artifactId=}).
 */
@Tag("dsp")
class TriEyeZeroInputLaneParityTest {

    private static final long ROWS = 3;
    private static final long COLS = 4;
    /** 2^31 + 5: past int32, so a diagonal narrowed to int wraps to -(2^31 - 5). */
    private static final long BEYOND_INT32 = (1L << 31) + 5;
    private static final long[] DIAGS = {0, 2, -1, BEYOND_INT32, -BEYOND_INT32};
    private static final long[] LANE_DIAGS = {2, BEYOND_INT32, -BEYOND_INT32};
    /** DECLARE_TYPES(tri): ALL_FLOATS, ALL_INTS. */
    private static final DataType[] TRI_TYPES = {
            DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE,
            DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
            DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64};
    /** describeEyeContract: ALL_FLOATS, ALL_INTS, BOOL. */
    private static final DataType[] EYE_TYPES = {
            DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE,
            DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
            DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64, DataType.BOOL};

    // ─── Cases ──────────────────────────────────────────────────────────────────

    static Stream<Arguments> triCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : TRI_TYPES)
            for (long diag : DIAGS) out.add(Arguments.of(type, diag));
        return out.stream();
    }

    static Stream<Arguments> eyeCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : EYE_TYPES) out.add(Arguments.of(type));
        return out.stream();
    }

    static Stream<Arguments> laneTriCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType type : TRI_TYPES)
                for (long diag : LANE_DIAGS) out.add(Arguments.of(lane, type, diag));
        return out.stream();
    }

    static Stream<Arguments> laneEyeCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType type : EYE_TYPES) out.add(Arguments.of(lane, type));
        return out.stream();
    }

    // ─── Expected values ────────────────────────────────────────────────────────

    /** out[r][c] = c <= r + k ? 1 : 0 (tri.cpp: fillAsTriangular(1., k, k, out, 'l') over a nullified output). */
    private static INDArray triangle(DataType type, long diag) {
        long[][] values = new long[(int) ROWS][(int) COLS];
        for (int r = 0; r < ROWS; r++)
            for (int c = 0; c < COLS; c++) values[r][c] = c <= r + diag ? 1 : 0;
        return Nd4j.createFromArray(values).castTo(type);
    }

    private static INDArray identity(DataType type) {
        long[][] values = new long[(int) ROWS][(int) COLS];
        for (int r = 0; r < ROWS; r++)
            for (int c = 0; c < COLS; c++) values[r][c] = r == c ? 1 : 0;
        return Nd4j.createFromArray(values).castTo(type);
    }

    private static INDArray nativeTri(DataType type, long diag) {
        return Nd4j.exec(new Tri(type, ROWS, COLS, diag))[0];
    }

    private static INDArray nativeEye(DataType type) {
        return Nd4j.exec(new Eye((int) ROWS, (int) COLS, type))[0];
    }

    /** Raw-bit equality: floating values widened to DOUBLE exactly, integral and bool values as longs. */
    static void assertSameBits(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        if (expected.dataType().isFPType()) {
            double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
            double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
            for (int i = 0; i < e.length; i++)
                assertEquals(Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i]),
                        context + ": element " + i + " expected " + e[i] + ", got " + a[i]);
        } else {
            assertArrayEquals(expected.dup('c').data().asLong(), actual.dup('c').data().asLong(), context);
        }
    }

    // ─── Reference lane ─────────────────────────────────────────────────────────

    /** The reference lane's verdict for {@code op}; on a clean match {@code outputs} receives what it wrote. */
    private static String referenceVerdict(DynamicCustomOp op, List<INDArray> outputs) {
        final OpContext context = KernelCatalogConstruction.eagerContextWithOutputs(op);
        try {
            final String verdict =
                    Nd4j.getNativeOps().evaluateOpOnReferenceLane(null, op.opHash(), context.contextPointer());
            for (INDArray output : context.getOutputArrays()) outputs.add(output.dup());
            return verdict;
        } finally {
            try {
                context.close();
            } catch (Exception e) {
                throw new RuntimeException("failed to close the reference-lane OpContext", e);
            }
        }
    }

    // ─── Lane execution ─────────────────────────────────────────────────────────

    /** Skips, naming the lane and backend, when the active artifact does not build {@code lane}. */
    private static void requireLaneBuilt(LaneUnderTest lane) {
        lane.requireRunnable();
        String refusal = lane.executionRefusal();
        assumeTrue(refusal == null, "lane not built: " + refusal);
    }

    /** Skips with the census cause when {@code lane}'s central coverage census does not admit {@code row} at {@code type}. */
    private static void requireLaneAdmits(LaneUnderTest lane, String row, DataType type) {
        assumeTrue(lane.takes(row, type),
                lane + " does not admit " + row + " at " + type + ": " + lane.coverageCause(row, type));
    }

    /**
     * The zero-input graph {@code build} makes, run down {@code lane} (the harness's lane selection: the lane's mode,
     * and for an AUTO-tagged lane its exclusive per-op pin, {@link LaneUnderTest#executeInLane}); {@code auditOp}'s
     * segment must be compiled by the lane. No placeholder: the op is the graph's only input-free source.
     */
    private static INDArray runInLane(LaneUnderTest lane, Function<SameDiff, SDVariable> build, String auditOp,
                                      String context) {
        Runnable restoreEnvironment = lane.applyEnvironment();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope ignored =
                     DspDiagnostics.scope(DspDiagnostics.COMPILE | lane.proofDiagnosticCategories())) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            SDVariable out = build.apply(sd);
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(lane.mode);
            INDArray result = lane.executeInLane(sd,
                    () -> sd.output(Collections.emptyMap(), out.name()).get(out.name()).dup(), context);
            lane.assertOpSegmentCompiledByLane(sd.dsp(), auditOp, context);
            return result;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnvironment.run();
        }
    }

    // ─── Tests ──────────────────────────────────────────────────────────────────

    /** tri resolves to a zero-input body row whose output-keyed signatures cover every native output type. */
    @Test
    void triAndEyeResolveToTheirKernelSpecRows() {
        KernelSpecContract tri = KernelSpecContract.contract("tri");
        assertNotNull(tri, "tri has no KernelSpec row");
        assertEquals("tri", tri.getName());
        assertEquals("CONSTANT_GENERATION", tri.getCategory());
        assertEquals(0, tri.getNumInputs(), "tri's row reads no tensor input");
        assertTrue(tri.isHasBody(), "tri's row states its values as a body");
        assertTrue(!tri.getSignatures().isEmpty(), "tri's row declares no signature");
        Set<DataType> covered = new HashSet<>();
        for (OpSignature sig : tri.getSignatures()) {
            assertTrue(sig.getInputs().isEmpty(), "a zero-input variant types no input: " + sig.getInputs());
            assertEquals("ANY_IN_MASK", sig.getOutputRule(), "a zero-input variant states its output mask");
            assertTrue(sig.isBodyDescribes(), "tri's body describes " + sig.getOutput());
            for (DataType type : sig.getOutput())
                assertTrue(covered.add(type), "two tri variants overlap on output " + type);
        }
        for (DataType type : TRI_TYPES)
            assertTrue(covered.contains(type), "tri's signatures miss native output type " + type);

        KernelSpecContract eye = KernelSpecContract.contract("eye");
        assertNotNull(eye, "eye has no KernelSpec row");
        assertEquals("eye", eye.getName());
        assertEquals("CONSTANT_GENERATION", eye.getCategory());
    }

    /** Native tri is the triangle c <= r + k, a diagonal past int32 included. */
    @ParameterizedTest(name = "tri/{0}/k={1}")
    @MethodSource("triCases")
    void nativeTriIsTheTriangle(DataType type, long diag) {
        assertSameBits(triangle(type, diag), nativeTri(type, diag), "native tri " + type + " k=" + diag);
    }

    /** The reference lane serves the zero-input tri call through its row and writes native's bits. */
    @ParameterizedTest(name = "tri/{0}/k={1}")
    @MethodSource("triCases")
    void referenceLaneServesTri(DataType type, long diag) {
        String context = "reference tri " + type + " k=" + diag;
        List<INDArray> reference = new ArrayList<>();
        String verdict = referenceVerdict(new Tri(type, ROWS, COLS, diag), reference);
        assertEquals("", verdict, context + ": the reference lane must serve the row, got: " + verdict);
        assertEquals(1, reference.size(), context + ": output count");
        assertSameBits(triangle(type, diag), reference.get(0), context + " against the triangle");
        assertSameBits(nativeTri(type, diag), reference.get(0), context + " against native");
    }

    /** The reference lane serves eye's iArg-only call (no tensor operand) through the EYE row. */
    @ParameterizedTest(name = "eye/{0}")
    @MethodSource("eyeCases")
    void referenceLaneServesEyeIArgOnlyCall(DataType type) {
        String context = "reference eye " + type;
        INDArray expected = nativeEye(type);
        assertSameBits(identity(type), expected, "native eye " + type + " against the identity");
        List<INDArray> reference = new ArrayList<>();
        String verdict = referenceVerdict(new Eye((int) ROWS, (int) COLS, type), reference);
        assertEquals("", verdict, context + ": the reference lane must serve the row, got: " + verdict);
        assertEquals(1, reference.size(), context + ": output count");
        assertSameBits(expected, reference.get(0), context + " against native");
    }

    /** Every lane whose census admits tri at the dtype compiles the zero-input SameDiff call and writes native's bits. */
    @ParameterizedTest(name = "{0}/tri/{1}/k={2}")
    @MethodSource("laneTriCases")
    void admittingLanesCompileTheZeroInputTriCall(LaneUnderTest lane, DataType type, long diag) {
        requireLaneBuilt(lane);
        requireLaneAdmits(lane, "tri", type);
        String context = lane + "/tri/" + type + "/k=" + diag;
        INDArray result = runInLane(lane, sd -> new Tri(sd, type, ROWS, COLS, diag).outputVariable(), "tri",
                context);
        assertSameBits(nativeTri(type, diag), result, context + ": lane vs native");
        assertSameBits(triangle(type, diag), result, context + ": lane vs the triangle");
    }

    /** Every lane whose census admits eye at the dtype compiles the iArg-only SameDiff call and writes native's bits. */
    @ParameterizedTest(name = "{0}/eye/{1}")
    @MethodSource("laneEyeCases")
    void admittingLanesCompileTheIArgOnlyEyeCall(LaneUnderTest lane, DataType type) {
        requireLaneBuilt(lane);
        requireLaneAdmits(lane, "eye", type);
        String context = lane + "/eye/" + type;
        INDArray result = runInLane(lane,
                sd -> new Eye(sd, (int) ROWS, (int) COLS, type, null).outputVariable(), "eye", context);
        assertSameBits(nativeEye(type), result, context + ": lane vs native");
    }
}
