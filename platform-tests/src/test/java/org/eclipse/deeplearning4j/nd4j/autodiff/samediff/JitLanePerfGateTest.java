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

import java.util.Arrays;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * [16M]-element throughput gate for the PTX_JIT lane's {@code PtxLibmModule}-spliced libm
 * wrappers (exp/log/sin/tanh/erf/pow/gelu), compared against NVRTC_JIT and eager native
 * execution of the same ops.
 * <p>
 * Per the standing performance mandate: the PTX lane must match native on performance as well
 * as on correctness (see {@link PtxKernelExprLaneParityTest} / {@link NvrtcEagerMathParityTest}
 * for the bit-exactness side of these same ops). A throughput regression here is a failure to
 * fix, not a number to merely report -- if the spliced {@code call.uni} path is measurably
 * slower than NVRTC or eager, the fix is to inline the spliced body at emission instead of
 * calling it, not to loosen this gate.
 * <p>
 * Methodology: the timed loop must avoid two measurement hazards that would otherwise mask the
 * true throughput of each lane:
 * <ul>
 *   <li>{@code SameDiff.output(...)} carries InferenceSession bookkeeping (listener dispatch,
 *       shape re-validation, result-map construction) on every call, which would uniformly
 *       inflate all three lanes' wall time far above kernel time -- including eager, not just the
 *       JIT lanes, masking true throughput differences. The timed loop instead uses {@link
 *       DspHandle#replay}, which skips that bookkeeping and is the same primitive production
 *       replay uses; {@code sd.output(...)} still runs during warmup to produce the compiled plan
 *       {@code replay} requires, and eager (no DSP plan exists) has no replay() analog so it keeps
 *       using {@code sd.output(...)} for both warmup and timing -- any gap between eager and the
 *       JIT lanes under this methodology is real and belongs to the native legacy-transform launch
 *       path, not to this harness.</li>
 *   <li>Every PTX {@code .visible .func} libm body is NVRTC-compiled once per (function, dtype,
 *       concrete sm) and cached for the process's lifetime ({@code PtxLibmModule}'s {@code
 *       g_libmCache}), not per plan -- a one-time NVRTC-invocation cost that a too-short per-op
 *       warmup could leak into the timed samples for whichever op first touches the cache. A
 *       dedicated small-array priming pass touches every (op, lane) pair once before any timed
 *       measurement begins, and the per-lane op order is rotated so no single op is first for
 *       every lane, keeping that cost out of every measured sample.</li>
 * </ul>
 * Every timed iteration ends with {@code Nd4j.getExecutioner().commit()} so the wall clock
 * includes actual device completion, not just kernel-launch/enqueue latency.
 * <p>
 * Isolating kernel-only time via {@code OpTimingTracker} or the DSP TIMING diagnostic category is
 * not reachable from {@code platform-tests}: {@code NativeDynamicShapePlan::setExecutionTimingEnabled}
 * has no {@link DspHandle} binding, and adding one would require touching the {@code nd4j-api}/JNI
 * surface. The {@code replay()}-based wall clock below is the best available measurement without
 * that.
 */
@Tag("dsp")
class JitLanePerfGateTest {

    private static final int ROWS = 4000;
    private static final int COLS = 4000;
    private static final long N = (long) ROWS * COLS; // 16,000,000 elements

    // Small-array priming graphs: just enough to force each op through compile and through the
    // first-ever (and process-lifetime-cached) NVRTC invocation for its libm wrapper, without
    // spending 16M-element time on a measurement we throw away.
    private static final int PRIME_ROWS = 4;
    private static final int PRIME_COLS = 32;
    private static final int PRIMING_ITERATIONS = 4;

    // Enough iterations to drive the DSP lifecycle (warmup -> freezeShapes -> pointer
    // stability -> backend capture -> replay) to steady state before any timed iteration, on
    // top of the global priming pass that already warmed every op/lane's JIT + libm caches.
    private static final int WARMUP_ITERATIONS = 20;
    private static final int TIMED_ITERATIONS = 30;

    // PTX must not be more than 15% slower than NVRTC or eager at steady state. This is a
    // regression gate, not a reporting threshold: exceeding it is a bug to fix (inline the
    // PtxLibmModule splice at emission) in the same change, never a reason to raise the bound.
    private static final double MAX_SLOWDOWN = 1.15;

    // All seven are arity-1 ops in LaneOp's shared catalog; "pow" here is the legacy scalar-pow
    // overload (LaneOp.SCALAR_POW, KernelSpec "scalar/Pow"), the one PtxLibmModule's spliced
    // pow wrapper actually serves -- same op NvrtcEagerMathParityTest's requireUnaryPow covers.
    private static final LaneOp[] OPS = {
            LaneOp.EXP, LaneOp.LOG, LaneOp.SIN, LaneOp.TANH, LaneOp.ERF,
            LaneOp.SCALAR_POW, LaneOp.GELU
    };

    private static INDArray input(LaneOp op, int rows, int cols) {
        INDArray base = Nd4j.rand(DataType.FLOAT, rows, cols);
        if (op == LaneOp.LOG) {
            // Strictly positive domain: log's zero-epsilon substitution is covered by
            // NvrtcEagerMathParityTest/PtxKernelExprLaneParityTest's own edge-case tests, not
            // by this throughput gate, which wants branch-free steady-state timing.
            return base.muli(4.0).addi(0.01);
        }
        return base.subi(0.5).muli(8.0); // (-4, 4)
    }

    private static SameDiff buildGraph(LaneOp op, int rows, int cols) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, rows, cols);
        // Pad with an identity-preserving multiply so the op under test consumes an in-segment
        // intermediate (a chained range), the same graph shape the parity tests use.
        SDVariable xPadded = x.mul(1.0);
        op.graph.build(sd, xPadded, null).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static LaneOp[] rotated(int offset) {
        LaneOp[] r = new LaneOp[OPS.length];
        for (int i = 0; i < OPS.length; i++) {
            r[i] = OPS[(i + offset) % OPS.length];
        }
        return r;
    }

    private static double median(double[] values) {
        double[] copy = values.clone();
        Arrays.sort(copy);
        int n = copy.length;
        return n % 2 == 0 ? (copy[n / 2 - 1] + copy[n / 2]) / 2.0 : copy[n / 2];
    }

    /**
     * Touches every (op, lane) pair once at a throwaway small size before any real measurement,
     * so the process-lifetime {@code PtxLibmModule}/NVRTC module-compile cost for every op is
     * already paid -- no op's first-ever JIT touch can land inside a later timed sample.
     */
    private static void primeJitCaches() {
        for (GraphExecutionMode mode : new GraphExecutionMode[] {GraphExecutionMode.NVRTC_JIT, GraphExecutionMode.PTX_JIT}) {
            for (LaneOp op : OPS) {
                boolean priorEnabled = InferenceSession.isDynamicShapePlanEnabled();
                InferenceSession.setDynamicShapePlanEnabled(true);
                try (SameDiff sd = buildGraph(op, PRIME_ROWS, PRIME_COLS)) {
                    sd.setGraphExecutionMode(mode);
                    sd.setDspAutoCompileEnabled(true);
                    sd.setDspNativeAutoCompileEnabled(true);
                    INDArray primeIn = input(op, PRIME_ROWS, PRIME_COLS);
                    Map<String, INDArray> in = new HashMap<>();
                    in.put("x", primeIn);
                    try {
                        for (int i = 0; i < PRIMING_ITERATIONS; i++) {
                            sd.output(in, "out");
                        }
                    } finally {
                        primeIn.close();
                    }
                } finally {
                    InferenceSession.setDynamicShapePlanEnabled(priorEnabled);
                }
            }
        }
        Nd4j.getExecutioner().commit();
    }

    private static final class Timing {
        final double medianMs;
        final double gbPerSec;

        Timing(double medianMs, double gbPerSec) {
            this.medianMs = medianMs;
            this.gbPerSec = gbPerSec;
        }
    }

    private static Timing timeMode(LaneOp op, GraphExecutionMode mode, boolean dspEnabled, INDArray x) {
        boolean priorEnabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(dspEnabled);
        try (SameDiff sd = buildGraph(op, ROWS, COLS)) {
            if (dspEnabled) {
                sd.setGraphExecutionMode(mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
            }
            Map<String, INDArray> in = new HashMap<>();
            in.put("x", x);

            // Compile + freeze + capture happen inside sd.output(); replay() (below) requires
            // a plan to already exist, so warmup always goes through output(), never replay().
            for (int i = 0; i < WARMUP_ITERATIONS; i++) {
                Map<String, INDArray> warmOut = sd.output(in, "out");
                if (!dspEnabled) {
                    closeOutputs(warmOut);
                }
            }
            Nd4j.getExecutioner().commit();

            DspHandle handle = null;
            if (dspEnabled) {
                handle = sd.dsp();
                assertTrue(handle.isCompiled(), op + "/" + mode + " must compile, not silently decline");
                assertTrue(handle.lifecycleSnapshot().isShapesFrozenOrReplaying(),
                        op + "/" + mode + " must reach frozen/replaying steady state within "
                                + WARMUP_ITERATIONS + " warmup iterations");
                assertTrue(handle.frozenExecCount() > 0, op + "/" + mode + ": no post-freeze execution");
            }

            double[] samplesMs = new double[TIMED_ITERATIONS];
            for (int i = 0; i < TIMED_ITERATIONS; i++) {
                long t0 = System.nanoTime();
                Map<String, INDArray> eagerOut = null;
                if (handle != null) {
                    // Same executor primitive as sd.output(), minus InferenceSession
                    // bookkeeping -- see DspHandle.replay()'s javadoc.
                    handle.replay(in);
                } else {
                    // Eager has no compiled plan to replay; sd.output() is the only path.
                    eagerOut = sd.output(in, "out");
                }
                Nd4j.getExecutioner().commit();
                samplesMs[i] = (System.nanoTime() - t0) / 1e6;
                if (eagerOut != null) {
                    closeOutputs(eagerOut);
                }
            }
            double medianMs = median(samplesMs);
            // One N-element FLOAT32 read (x) plus one N-element FLOAT32 write (out).
            double bytes = 2.0 * N * Float.BYTES;
            double gbPerSec = (bytes / (medianMs / 1000.0)) / 1e9;
            return new Timing(medianMs, gbPerSec);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(priorEnabled);
        }
    }

    private static void closeOutputs(Map<String, INDArray> outputs) {
        if (outputs == null) {
            return;
        }
        for (INDArray arr : outputs.values()) {
            if (arr != null && arr.closeable() && !arr.wasClosed()) {
                arr.close();
            }
        }
    }

    @Test
    void ptxMatchesNvrtcAndEagerThroughputAt16MElements() {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "Requires a CUDA JIT backend");

        Map<LaneOp, INDArray> inputs = new EnumMap<>(LaneOp.class);
        for (LaneOp op : OPS) {
            inputs.put(op, input(op, ROWS, COLS));
        }

        try {
        primeJitCaches();

        // Independent rotations per lane: no op is first for every lane, so a one-time
        // compile/module-load cost (if any slipped past priming+warmup anyway) cannot
        // systematically penalize the same op across all three measurements.
        Map<LaneOp, Timing> eager = new EnumMap<>(LaneOp.class);
        for (LaneOp op : rotated(1)) {
            eager.put(op, timeMode(op, null, false, inputs.get(op)));
        }
        Map<LaneOp, Timing> nvrtc = new EnumMap<>(LaneOp.class);
        for (LaneOp op : rotated(3)) {
            nvrtc.put(op, timeMode(op, GraphExecutionMode.NVRTC_JIT, true, inputs.get(op)));
        }
        Map<LaneOp, Timing> ptx = new EnumMap<>(LaneOp.class);
        for (LaneOp op : rotated(5)) {
            ptx.put(op, timeMode(op, GraphExecutionMode.PTX_JIT, true, inputs.get(op)));
        }

        StringBuilder report = new StringBuilder("PTX vs NVRTC vs eager throughput at ").append(N)
                .append(" FLOAT32 elements (replay()-timed, ").append(TIMED_ITERATIONS)
                .append(" samples, median reported):\n");
        StringBuilder failures = new StringBuilder();

        for (LaneOp op : OPS) {
            Timing e = eager.get(op);
            Timing nv = nvrtc.get(op);
            Timing px = ptx.get(op);

            report.append(String.format(
                    "  %-12s eager=%8.3fms (%6.1f GB/s)  nvrtc=%8.3fms (%6.1f GB/s)  "
                            + "ptx=%8.3fms (%6.1f GB/s)  ptx/nvrtc=%.2fx  ptx/eager=%.2fx%n",
                    op, e.medianMs, e.gbPerSec, nv.medianMs, nv.gbPerSec,
                    px.medianMs, px.gbPerSec,
                    px.medianMs / nv.medianMs, px.medianMs / e.medianMs));

            if (px.medianMs > nv.medianMs * MAX_SLOWDOWN) {
                failures.append("  FAIL: PTX ").append(op).append(" is ")
                        .append(String.format("%.2fx", px.medianMs / nv.medianMs))
                        .append(" slower than NVRTC (budget ").append(MAX_SLOWDOWN).append("x): ")
                        .append(px.medianMs).append("ms vs ").append(nv.medianMs).append("ms\n");
            }
            if (px.medianMs > e.medianMs * MAX_SLOWDOWN) {
                failures.append("  FAIL: PTX ").append(op).append(" is ")
                        .append(String.format("%.2fx", px.medianMs / e.medianMs))
                        .append(" slower than eager native (budget ").append(MAX_SLOWDOWN).append("x): ")
                        .append(px.medianMs).append("ms vs ").append(e.medianMs).append("ms\n");
            }
            // The JIT lanes must be >= eager -- NVRTC itself is gated
            // against eager too, not just PTX against NVRTC/eager.
            if (nv.medianMs > e.medianMs * MAX_SLOWDOWN) {
                failures.append("  FAIL: NVRTC ").append(op).append(" is ")
                        .append(String.format("%.2fx", nv.medianMs / e.medianMs))
                        .append(" slower than eager native (budget ").append(MAX_SLOWDOWN).append("x): ")
                        .append(nv.medianMs).append("ms vs ").append(e.medianMs).append("ms\n");
            }
        }

        System.out.println(report);
        assertTrue(failures.length() == 0,
                "PTX throughput regression vs NVRTC/eager at 16M elements:\n" + report + failures);
        } finally {
            for (INDArray arr : inputs.values()) {
                if (arr != null && arr.closeable() && !arr.wasClosed()) {
                    arr.close();
                }
            }
        }
    }
}
