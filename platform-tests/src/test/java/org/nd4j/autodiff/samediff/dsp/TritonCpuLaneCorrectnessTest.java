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
package org.nd4j.autodiff.samediff.dsp;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.LaneUnderTest;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.nd4j.autodiff.samediff.dsp.TritonCpuLaneAssertions.assertRanInTritonCpu;

/**
 * Correctness cells for the CPU Triton lane (TritonCpuTarget / CpuKernelLauncher /
 * TritonCpuGraphBackend, graph/gpu/). {@code isTritonAvailable()} is the single gate
 * (same idiom as {@link TritonOrderedReductionCorrectnessTest}, which already covers the
 * REDUCTION cell generically for every backend TRITON resolves to, GPU or CPU): it is
 * {@code true} on CPU only once {@code TritonCpuGraphBackend}'s own backend-init self-check
 * has compiled and executed one canonical kernel through this exact pipeline and verified it
 * against a reference value (admission == build, never a compile-time constant).
 *
 * <p>The catalog-driven {@code KernelSpecLaneRowParityTest} already auto-generates one case
 * per (TRITON, row, dtype) the native coverage report lists, for unary/binary elementwise
 * generically. This class adds the cells that test specifically do not: an explicit
 * multi-op FUSED elementwise range (one compiled island, not one kernel per op), a cache
 * round-trip across two independent plan builds (the same {@code TritonCpuGraphBackend}
 * singleton compiles both; the second build must reuse the first's compiled artifact, not
 * recompile and not diverge), a matmul forced through the SERIAL_FMA K-loop (bit-exact: the
 * shared emitter EXPANDs it into explicit rnFma ops), and a default TILED_DOT matmul, which
 * reaches tt.dot and createConvertDotToFMA and is held to {@link MatmulContractionBound}
 * like every other lane's dot (ADR-0155 section 8).
 */
public class TritonCpuLaneCorrectnessTest {

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.getEnvironment().isCPU() && Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    /** The rows each compiled range runs, by registered name: the central catalog declares the lane's bound for
     *  them (a vendor-evaluated transcendental), and a range whose rows declare none is held bit-exact. */
    private static final List<String> ADD = List.of("add");
    private static final List<String> CAST_ADD = List.of("cast", "add");
    private static final List<String> SCALED_TANH_SUM = List.of("tanh", "mul_scalar", "add");
    private static final List<String> FOUR_OP_CHAIN = List.of("tanh", "add_scalar", "multiply", "sub_scalar");

    /** Triton CPU against native: native's bits, or the bound the central catalog declares for {@code rows} on
     *  the Triton lane (ADR-0184 decision 5). The tolerance is never stated here. */
    private static void assertMatchesNative(String context, List<String> rows, INDArray expected, INDArray actual) {
        KernelCatalogComparison.assertLaneMatchesNative(LaneUnderTest.TRITON, rows, context + " vs native",
                expected, actual);
    }

    /** True when {@code a} and {@code b} hold the same raw bits, element for element, in logical order. */
    private static boolean sameBits(INDArray a, INDArray b) {
        float[] left = a.dup('c').data().asFloat();
        float[] right = b.dup('c').data().asFloat();
        if (left.length != right.length) return false;
        for (int i = 0; i < left.length; i++) {
            if (Float.floatToRawIntBits(left[i]) != Float.floatToRawIntBits(right[i])) return false;
        }
        return true;
    }

    // ─── Elementwise: unary + binary fused into one range ──────────────────────

    @Test
    public void testFusedUnaryBinaryElementwiseRangeMatchesNative() {
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");

        final boolean prevCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);

            INDArray x = Nd4j.linspace(-3, 3, 24, DataType.FLOAT).reshape(4, 6);
            INDArray y = Nd4j.linspace(0.1, 2.4, 24, DataType.FLOAT).reshape(4, 6);

            SameDiff sd = SameDiff.create();
            SDVariable px = sd.placeHolder("x", DataType.FLOAT, 4, 6);
            SDVariable py = sd.placeHolder("y", DataType.FLOAT, 4, 6);
            // tanh(x) * 2  +  y   -- two unary ops and one binary op chained into
            // what the greedy range-extension in TritonCpuGraphBackend::compileSegment
            // should fuse into a single compiled island, not three kernels.
            SDVariable out = sd.math().tanh("t", px).mul(2.0).add("out", py);
            sd.setGraphExecutionMode(GraphExecutionMode.TRITON);

            Map<String, INDArray> feeds = Collections.unmodifiableMap(
                    new HashMap<String, INDArray>() {{ put("x", x); put("y", y); }});
            INDArray actual = null;
            for (int i = 0; i < 4; i++) {
                actual = sd.output(feeds, "out").get("out");
            }
            assertRanInTritonCpu(sd, "fused elementwise range");

            INDArray expected = Transforms.tanh(x, true).mul(2.0).add(y);
            assertMatchesNative("fused elementwise range", SCALED_TANH_SUM, expected, actual);
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(prevCompileAll);
        }
    }

    // ─── Cache round-trip across two independent plan builds ───────────────────

    @Test
    public void testCacheRoundTripAcrossTwoPlanBuilds() {
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");

        final boolean prevCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);

            INDArray x1 = Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(3, 4);
            INDArray y1 = Nd4j.linspace(0.5, 6.0, 12, DataType.FLOAT).reshape(3, 4);
            INDArray firstBuild = runAddGraphOnce(x1, y1);
            INDArray expected1 = x1.add(y1);
            assertMatchesNative("first plan build", ADD, expected1, firstBuild);

            // A second, independent SameDiff/plan build with the SAME op topology and
            // shape: TritonCpuGraphBackend is a process-wide singleton
            // (getInstance()), so its cache_ map must serve this build's
            // compileSegment() a hit for the identical (startSlot, endSlot,
            // shapeKey, dtypeHash) key the first build compiled -- and, hit or
            // miss, the executed result must still match native on the new build's
            // own (different) input values.
            INDArray x2 = Nd4j.linspace(-5, 6, 12, DataType.FLOAT).reshape(3, 4);
            INDArray y2 = Nd4j.linspace(2.0, 13.0, 12, DataType.FLOAT).reshape(3, 4);
            INDArray secondBuild = runAddGraphOnce(x2, y2);
            INDArray expected2 = x2.add(y2);
            assertMatchesNative("second (cache-reusing) plan build", ADD, expected2, secondBuild);
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(prevCompileAll);
        }
    }

    private static INDArray runAddGraphOnce(INDArray x, INDArray y) {
        SameDiff sd = SameDiff.create();
        SDVariable px = sd.placeHolder("x", DataType.FLOAT, 3, 4);
        SDVariable py = sd.placeHolder("y", DataType.FLOAT, 3, 4);
        px.add("out", py);
        sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
        INDArray actual = null;
        for (int i = 0; i < 4; i++) {
            actual = sd.output(feeds(x, y), "out").get("out");
        }
        assertRanInTritonCpu(sd, "add graph");
        return actual;
    }

    // ─── Cache-key distinctness: segment-internal dtype must not collide ───────
    //
    // GraphBackendCommon.h's shared SegmentCacheKey gained a segInternalDtypeHash
    // field (and Hexagon's own key -- the one other lane that lacked it -- was
    // migrated onto that shared type) so that two segments sharing one
    // external shapeKey but differing only in a segment-internal (produced-and
    // -consumed-only-inside-the-range) array's dtype do not collide on one
    // compiled-kernel cache entry. TritonCpuGraphBackend's own SegmentCacheKey
    // already carried this field before that fix (TritonCpuGraphBackend.h), so
    // this proves the end-to-end INVARIANT on the one lane this suite can
    // actually execute: the x/y external placeholders and the final `add`
    // keep the same FLOAT32 shape and op topology (same external shapeKey)
    // across both variants below; only the internal cast's target dtype
    // differs. A collision would silently reuse one variant's compiled
    // kernel for the other and produce the WRONG numeric result (INT8
    // saturates values above 127; INT32 does not), not a crash -- so the
    // fixture asserts the two expected values actually differ, or this test
    // would not distinguish a collision from a coincidence.
    @Test
    public void testSegmentInternalDtypeDifferenceDoesNotCollideCache() {
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");

        final boolean prevCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);

            INDArray x = Nd4j.linspace(100, 320, 12, DataType.FLOAT).reshape(3, 4);
            INDArray y = Nd4j.linspace(0.1, 1.2, 12, DataType.FLOAT).reshape(3, 4);

            INDArray expectedInt32 = x.castTo(DataType.INT32).castTo(DataType.FLOAT).add(y);
            INDArray expectedInt8 = x.castTo(DataType.INT8).castTo(DataType.FLOAT).add(y);
            assertTrue(!sameBits(expectedInt32, expectedInt8),
                    "test fixture error: INT32- and INT8-internal casts produced the same expected "
                            + "result (x must contain values outside INT8 range for this test to mean anything): "
                            + "int32=" + expectedInt32 + " int8=" + expectedInt8);

            INDArray actualInt32 = runInternalCastGraphOnce(x, y, DataType.INT32);
            INDArray actualInt8 = runInternalCastGraphOnce(x, y, DataType.INT8);

            assertMatchesNative("INT32-internal variant", CAST_ADD, expectedInt32, actualInt32);
            assertMatchesNative("INT8-internal variant (a cache collision with the INT32 variant above "
                    + "would reproduce its result here instead)", CAST_ADD, expectedInt8, actualInt8);
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(prevCompileAll);
        }
    }

    private static INDArray runInternalCastGraphOnce(INDArray x, INDArray y, DataType internalType) {
        SameDiff sd = SameDiff.create();
        SDVariable px = sd.placeHolder("x", DataType.FLOAT, 3, 4);
        SDVariable py = sd.placeHolder("y", DataType.FLOAT, 3, 4);
        px.castTo(internalType).castTo(DataType.FLOAT).add("out", py);
        sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
        INDArray actual = null;
        for (int i = 0; i < 4; i++) {
            actual = sd.output(feeds(x, y), "out").get("out");
        }
        assertRanInTritonCpu(sd, internalType + "-internal cast graph");
        return actual;
    }

    // ─── Cache-key distinctness: baked scalars and baked strides ───────────────
    //
    // The emitted Triton-CPU kernel writes every scalar argument as a literal and
    // every operand's strides into its addressing. TritonCpuGraphBackend's cache is
    // a process-wide singleton keyed without a segment instance, so its key must
    // carry kernelspec::segmentEmissionIdentity (graph/kernelspec/
    // SegmentEmissionIdentity.h), which states those values for every member
    // operand, boundary and internal. Each case below builds two independent plans
    // that are identical except for one baked value, runs them interleaved (so a
    // shared artifact would be served to whichever runs second), and checks each
    // against native. A collision reproduces the other variant's result.

    @Test
    public void testBakedScalarDifferenceDoesNotCollideCache() {
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");

        final boolean prevCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);

            INDArray x = Nd4j.linspace(-3, 3, 24, DataType.FLOAT).reshape(4, 6);
            INDArray y = Nd4j.linspace(0.1, 2.4, 24, DataType.FLOAT).reshape(4, 6);
            Map<String, INDArray> feeds = feeds(x, y);

            SameDiff positive = scaledAddGraph(2.5);
            SameDiff negative = scaledAddGraph(-1.25);
            // scaledAddGraph computes tanh(x) * scalar + y.
            INDArray tanhX = Transforms.tanh(x, true);
            INDArray expectedPositive = tanhX.mul(2.5).add(y);
            INDArray expectedNegative = tanhX.mul(-1.25).add(y);
            assertTrue(!sameBits(expectedPositive, expectedNegative),
                    "test fixture error: the two scalar variants must produce different results");

            for (int i = 0; i < 4; i++) {
                INDArray actualPositive = positive.output(feeds, "out").get("out");
                INDArray actualNegative = negative.output(feeds, "out").get("out");
                assertMatchesNative("iteration " + i + ": scalar 2.5 variant", SCALED_TANH_SUM,
                        expectedPositive, actualPositive);
                assertMatchesNative("iteration " + i + ": scalar -1.25 variant (a shared artifact "
                        + "would reproduce the 2.5 variant here)", SCALED_TANH_SUM, expectedNegative, actualNegative);
            }
            assertRanInTritonCpu(positive, "scalar 2.5 variant");
            assertRanInTritonCpu(negative, "scalar -1.25 variant");
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(prevCompileAll);
        }
    }

    private static SameDiff scaledAddGraph(double scalar) {
        SameDiff sd = SameDiff.create();
        SDVariable px = sd.placeHolder("x", DataType.FLOAT, 4, 6);
        SDVariable py = sd.placeHolder("y", DataType.FLOAT, 4, 6);
        sd.math().tanh("t", px).mul(scalar).add("out", py);
        sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
        return sd;
    }

    @Test
    public void testBakedStrideDifferenceDoesNotCollideCache() {
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");

        final boolean prevCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);

            INDArray cOrder = Nd4j.linspace(-3, 3, 24, DataType.FLOAT).reshape('c', 4, 6);
            INDArray fOrder = cOrder.dup('f');
            // A [6,4] C-order buffer transposed: logical [4,6] with strides (1, 4).
            INDArray transposedView = cOrder.transpose().dup('c').transpose();
            INDArray y = Nd4j.linspace(0.1, 2.4, 24, DataType.FLOAT).reshape(4, 6);
            assertArrayEquals(new long[] {4, 6}, transposedView.shape());
            assertTrue(sameBits(cOrder, fOrder) && sameBits(cOrder, transposedView),
                    "test fixture error: the three layouts must hold the same logical values");

            // The three plans share op topology, dtypes, extents and scalars; only the
            // x operand's strides differ. Every variant has the same logical answer, so
            // a kernel addressed for another variant's strides reads permuted values.
            INDArray expected = Transforms.tanh(cOrder, true).mul(2.0).add(y);
            SameDiff[] graphs = {scaledAddGraph(2.0), scaledAddGraph(2.0), scaledAddGraph(2.0)};
            INDArray[] inputs = {cOrder, fOrder, transposedView};
            String[] names = {"c-order", "f-order", "transposed view"};

            for (int i = 0; i < 4; i++) {
                for (int v = 0; v < graphs.length; v++) {
                    INDArray actual = graphs[v].output(feeds(inputs[v], y), "out").get("out");
                    assertMatchesNative("iteration " + i + ": " + names[v] + " x", SCALED_TANH_SUM, expected, actual);
                }
            }
            for (int v = 0; v < graphs.length; v++) assertRanInTritonCpu(graphs[v], names[v] + " x");
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(prevCompileAll);
        }
    }

    private static Map<String, INDArray> feeds(INDArray x, INDArray y) {
        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("x", x);
        feeds.put("y", y);
        return Collections.unmodifiableMap(feeds);
    }

    // ─── Matmul forced through SERIAL_FMA: bit-exact. ──────────────────────────

    @Test
    public void testSerialFmaMatmulFloatMatchesNativeBitExact() {
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");
        assertSerialFmaMatmulMatchesNative(DataType.FLOAT);
    }

    @Test
    public void testSerialFmaMatmulDoubleMatchesNativeBitExact() {
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");
        assertSerialFmaMatmulMatchesNative(DataType.DOUBLE);
    }

    private static void assertSerialFmaMatmulMatchesNative(DataType type) {
        final boolean prevCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);

            long[] aShape = {3, 5};
            long[] bShape = {5, 4};
            INDArray a = Nd4j.linspace(-1.0, 1.0, 15, type).reshape(aShape);
            INDArray b = Nd4j.linspace(0.25, 1.75, 20, type).reshape(bShape);

            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", type, aShape);
            SDVariable y = sd.placeHolder("y", type, bShape);
            // Mmul.Arithmetic.SERIAL_FMA: the explicit, strictly-ascending-K,
            // per-step-rounded recurrence (MatmulContract::kind == SERIAL_FMA) --
            // the shared Triton emitter EXPANDs this into explicit rnFma ops
            // (TritonReproducibleArithmetic.cpp's CPU case, added this round) and
            // never reaches a tt.dot op at all.
            new Mmul(sd, x, y, MMulTranspose.allFalse(), Mmul.Arithmetic.SERIAL_FMA)
                    .outputVariable().rename("out");
            sd.setGraphExecutionMode(GraphExecutionMode.TRITON);

            Map<String, INDArray> feeds = Collections.unmodifiableMap(
                    new HashMap<String, INDArray>() {{ put("x", a); put("y", b); }});
            INDArray actual = null;
            for (int i = 0; i < 4; i++) {
                actual = sd.output(feeds, "out").get("out");
            }
            assertRanInTritonCpu(sd, type + " SERIAL_FMA matmul");

            // Native reference: the same SERIAL_FMA op, run eagerly with DSP
            // disabled -- the one SameDiff graph both paths share, so "native" and
            // "Triton-compiled" mean the identical op, not a different mmul overload.
            INDArray expected = nativeMatmul(feeds, type, aShape, bShape, Mmul.Arithmetic.SERIAL_FMA);

            KernelCatalogComparison.assertBitExact(type + " SERIAL_FMA matmul (Triton CPU)", expected, actual);
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(prevCompileAll);
        }
    }

    // ─── Default (TILED_DOT) matmul: tt.dot through createConvertDotToFMA, held to
    //     MatmulContractionBound. ──────────────────────────────────────────────

    @Test
    public void testTiledDotMatmulFloatMatchesNativeWithinContractionBound() {
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");
        assertTiledDotMatmulMatchesNative(DataType.FLOAT);
    }

    @Test
    public void testTiledDotMatmulDoubleMatchesNativeWithinContractionBound() {
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");
        assertTiledDotMatmulMatchesNative(DataType.DOUBLE);
    }

    private static void assertTiledDotMatmulMatchesNative(DataType type) {
        final boolean prevCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);

            // K = 37 spans more than one contraction tile, so the dot's own
            // accumulation order genuinely differs from a serial K-loop.
            long[] aShape = {6, 37};
            long[] bShape = {37, 5};
            INDArray a = Nd4j.linspace(-1.3, 1.1, 6 * 37, type).reshape(aShape);
            INDArray b = Nd4j.linspace(0.7, -0.9, 37 * 5, type).reshape(bShape);

            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", type, aShape);
            SDVariable y = sd.placeHolder("y", type, bShape);
            // Arithmetic.LEGACY (iArg 3 = 0) is MatmulContract's TILED_DOT.
            new Mmul(sd, x, y, MMulTranspose.allFalse(), Mmul.Arithmetic.LEGACY)
                    .outputVariable().rename("out");
            sd.setGraphExecutionMode(GraphExecutionMode.TRITON);

            Map<String, INDArray> feeds = Collections.unmodifiableMap(
                    new HashMap<String, INDArray>() {{ put("x", a); put("y", b); }});
            INDArray actual = null;
            for (int i = 0; i < 4; i++) {
                actual = sd.output(feeds, "out").get("out");
            }
            assertRanInTritonCpu(sd, type + " TILED_DOT matmul");

            INDArray expected = nativeMatmul(feeds, type, aShape, bShape, Mmul.Arithmetic.LEGACY);
            assertArrayEquals(expected.shape(), actual.shape());
            MatmulContractionBound.assertWithin(type + " TILED_DOT matmul (Triton CPU)", expected, actual,
                    MatmulContractionBound.bound(a, b, false, false, false, 1.0,
                            MatmulContractionBound.unitRoundoff(type)));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(prevCompileAll);
        }
    }

    // Native reference: the same op, run with DSP disabled -- the one SameDiff
    // graph both paths share, so "native" and "Triton-compiled" mean the
    // identical op, not a different mmul overload.
    private static INDArray nativeMatmul(Map<String, INDArray> feeds, DataType type, long[] aShape, long[] bShape,
                                         Mmul.Arithmetic arithmetic) {
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            InferenceSession.setDynamicShapePlanEnabled(false);
            try (SameDiff nativeSd = SameDiff.create()) {
                SDVariable nx = nativeSd.placeHolder("x", type, aShape);
                SDVariable ny = nativeSd.placeHolder("y", type, bShape);
                new Mmul(nativeSd, nx, ny, MMulTranspose.allFalse(), arithmetic).outputVariable().rename("out");
                return nativeSd.output(feeds, "out").get("out").dup();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }
    }

    // ─── Greedy range-admission gate (ADR-0141, "Emission-time range admission")
    //
    // TritonCpuGraphBackend::obtainProgram now runs
    // kernelspec::admitRangeOnRegisteredLane(kEngineTriton, ...) on the single-slot
    // native/Triton routing decision AND on every candidate the greedy range-growth
    // loop considers, in addition to the existing tritonRangeRejection checks. This
    // is a positive regression case only: dispatchWorkingSetRejection (the one
    // predicate this new call adds beyond what tritonRangeRejection already ran for
    // a multi-member candidate) only ever rejects when the engine's DeviceProfile
    // sets fusedWorkingSetBytes > 0, and TritonCpuGraphBackend's own device profile
    // never does (only Hexagon's TCM-backed profile does, among every registered
    // lane) -- so there is no way to drive a genuine rejection from this gate
    // through a SameDiff graph today. This case instead proves the gate's addition
    // does not regress a four-op chain that must still greedily fuse into one
    // compiled range and both extend through, and execute correctly in, Triton CPU.
    @Test
    public void testGreedyRangeAdmissionGateDoesNotRejectValidFusedChain() {
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");

        final boolean prevCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);

            INDArray x = Nd4j.linspace(-3, 3, 24, DataType.FLOAT).reshape(4, 6);
            INDArray y = Nd4j.linspace(0.1, 2.4, 24, DataType.FLOAT).reshape(4, 6);

            SameDiff sd = SameDiff.create();
            SDVariable px = sd.placeHolder("x", DataType.FLOAT, 4, 6);
            SDVariable py = sd.placeHolder("y", DataType.FLOAT, 4, 6);
            // Four chained elementwise ops: each one is an extra candidate the
            // greedy loop in obtainProgram must grow the range through, so the
            // new admitRangeOnRegisteredLane call runs at every one of those
            // extension steps (and at the initial single-slot routing decision),
            // not just once.
            SDVariable out = sd.math().tanh("t", px).add(1.0).mul(py).sub(0.5).rename("out");
            sd.setGraphExecutionMode(GraphExecutionMode.TRITON);

            Map<String, INDArray> feeds = feeds(x, y);
            INDArray actual = null;
            for (int i = 0; i < 4; i++) {
                actual = sd.output(feeds, "out").get("out");
            }
            assertRanInTritonCpu(sd, "greedy range admission gate regression");

            INDArray expected = Transforms.tanh(x, true).add(1.0).mul(y).sub(0.5);
            assertMatchesNative("four-op chain after adding the range-admission gate", FOUR_OP_CHAIN, expected,
                    actual);
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(prevCompileAll);
        }
    }

    // ─── a*b+c: the lane's declared NativeFmaPolicy against native rounding ────
    //
    // The CPU Triton lane must round a single-product sum exactly as the native
    // CPU artifact does. Every input below is chosen so a fused multiply-add
    // (one rounding) and a separate multiply then add (two roundings) give
    // different FLOAT32 results, so a lane that contracts where native does not
    // (or the reverse) fails bit-exactness instead of hiding inside an epsilon.

    /** hardsigmoid's body is storageRound(0.2f * x) + 0.5: a single-product sum inside ONE op. */
    @Test
    public void testHardSigmoidSingleProductSumIsBitExactAgainstNative() {
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");

        float[] inputs = new float[64];
        int found = 0;
        for (int i = 0; i < 100_000 && found < inputs.length; i++) {
            float x = (float) (-2.4 + 4.8 * i / 100_000.0);
            if (separateHardSigmoid(x) != Math.fma(0.2f, x, 0.5f)) inputs[found++] = x;
        }
        assertTrue(found == inputs.length, "only " + found + " inputs separate FMA from separate rounding");

        INDArray x = Nd4j.createFromArray(inputs);
        INDArray nativeResult = Transforms.hardSigmoid(x, true);
        for (int i = 0; i < inputs.length; i++) {
            assertTrue(Float.floatToIntBits(nativeResult.getFloat(i)) == Float.floatToIntBits(separateHardSigmoid(inputs[i])),
                    "native hardsigmoid(" + inputs[i] + ") = " + nativeResult.getFloat(i)
                            + " is not the separately rounded value " + separateHardSigmoid(inputs[i])
                            + ": this native artifact contracts a*b+c, so the CPU lanes' SEPARATE declaration is untrue");
        }

        final boolean prevCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            SameDiff sd = SameDiff.create();
            SDVariable px = sd.placeHolder("x", DataType.FLOAT, inputs.length);
            sd.nn().hardSigmoid("out", px);
            sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
            Map<String, INDArray> feeds = Collections.singletonMap("x", x);
            INDArray actual = null;
            for (int i = 0; i < 4; i++) {
                actual = sd.output(feeds, "out").get("out");
            }
            assertRanInTritonCpu(sd, "hardsigmoid single-product sum");
            assertBitExact(nativeResult, actual, "hardsigmoid");
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(prevCompileAll);
        }
    }

    /** x * y + z across two ops fused into one compiled range. */
    @Test
    public void testMulAddRangeIsBitExactAgainstNative() {
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");

        float[] a = new float[64];
        float[] b = new float[64];
        float[] c = new float[64];
        int found = 0;
        for (int i = 1; i < 100_000 && found < a.length; i++) {
            float x = 1.0f + i * 0x1.0p-20f;
            float y = 1.0f + (i * 7 % 4093) * 0x1.0p-13f;
            float z = -(x * y);
            if (x * y + z != Math.fma(x, y, z)) {
                a[found] = x;
                b[found] = y;
                c[found] = z;
                found++;
            }
        }
        assertTrue(found == a.length, "only " + found + " inputs separate FMA from separate rounding");

        INDArray x = Nd4j.createFromArray(a);
        INDArray y = Nd4j.createFromArray(b);
        INDArray z = Nd4j.createFromArray(c);
        INDArray nativeResult = x.mul(y).add(z);

        final boolean prevCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            SameDiff sd = SameDiff.create();
            SDVariable px = sd.placeHolder("x", DataType.FLOAT, a.length);
            SDVariable py = sd.placeHolder("y", DataType.FLOAT, a.length);
            SDVariable pz = sd.placeHolder("z", DataType.FLOAT, a.length);
            px.mul(py).add("out", pz);
            sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("x", x);
            feeds.put("y", y);
            feeds.put("z", z);
            INDArray actual = null;
            for (int i = 0; i < 4; i++) {
                actual = sd.output(feeds, "out").get("out");
            }
            assertRanInTritonCpu(sd, "mul+add range");
            assertBitExact(nativeResult, actual, "x * y + z");
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(prevCompileAll);
        }
    }

    private static float separateHardSigmoid(float x) {
        float product = 0.2f * x;
        return product + 0.5f;
    }

    private static void assertBitExact(INDArray expected, INDArray actual, String what) {
        assertArrayEquals(expected.shape(), actual.shape());
        for (long i = 0; i < expected.length(); i++) {
            float e = expected.getFloat(i);
            float a = actual.getFloat(i);
            assertTrue(Float.floatToIntBits(e) == Float.floatToIntBits(a),
                    what + " element " + i + ": CPU Triton " + a + " vs native " + e
                            + " -- the lane's FMA contraction disagrees with native rounding");
        }
    }
}
