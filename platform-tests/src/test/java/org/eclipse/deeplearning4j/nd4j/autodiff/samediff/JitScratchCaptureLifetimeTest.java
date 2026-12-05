/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNormBp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Scratch-bearing JIT modules must survive capture, repeated replay, peer-plan
 * retirement, and their own explicit cache retirement/rebuild. REDUCE uses a
 * full-array grid fold (partial/merge scratch); NORM uses layer_norm_bp's
 * parameter-gradient scratch and requests every output. No execution mode is
 * forced and no native decline/supply can satisfy the required emission gate.
 *
 * Two live plans exercise independent replay owners. They do not, by themselves,
 * prove two handle retains on the exact same CUmodule: that registry invariant
 * also needs a native ownership-level witness.
 */
@Tag("dsp")
class JitScratchCaptureLifetimeTest {
    enum Program {
        REDUCE("reduce_sum", new String[]{"out"}),
        NORM("layer_norm_bp", new String[]{"dx", "dg", "db"});

        final String row;
        final String[] outputs;

        Program(String row, String[] outputs) {
            this.row = row;
            this.outputs = outputs;
        }
    }

    static Stream<Arguments> scratchPrograms() {
        return Stream.of("NVRTC", "PTX Template").flatMap(backend ->
                Stream.of(DataType.FLOAT, DataType.DOUBLE).flatMap(dtype ->
                        Stream.of(Program.values()).map(program -> Arguments.of(backend, dtype, program))));
    }

    private static SameDiff graph(Program program, DataType dtype) {
        SameDiff sd = SameDiff.create();
        if (program == Program.REDUCE) {
            // A scalar full-array fold, not one short row per output: the
            // central native fold order spreads this input over multiple blocks.
            SDVariable x = sd.placeHolder("x", dtype, 65537);
            x.mul(1.0).sum().rename("out");
        } else {
            SDVariable x = sd.placeHolder("x", dtype, 5, 33);
            SDVariable gain = sd.placeHolder("gain", dtype, 33);
            SDVariable bias = sd.placeHolder("bias", dtype, 33);
            SDVariable grad = sd.placeHolder("grad", dtype, 5, 33);
            SDVariable[] gradients = new LayerNormBp(sd, x, gain, bias, grad, true, 1).outputVariables();
            assertEquals(3, gradients.length, "NORM scratch witness must include parameter gradients");
            for (int i = 0; i < gradients.length; ++i) gradients[i].rename(program.outputs[i]);
        }
        sd.setOutputs(program.outputs);
        return sd;
    }

    private static INDArray values(DataType dtype, long[] shape, int phase, int salt) {
        int length = 1;
        for (long extent : shape) length = Math.multiplyExact(length, Math.toIntExact(extent));
        double[] data = new double[length];
        for (int i = 0; i < length; ++i) {
            // Binary fractions, nonconstant rows, and changing gradient/gain
            // values make frozen input or reused scratch visible in every output.
            data[i] = ((i * 7 + salt) % 23 - 11) * (phase + 1) / 16.0 + phase / 32.0;
        }
        INDArray raw = Nd4j.create(data, shape);
        if (raw.dataType() == dtype) return raw;
        try (INDArray owned = raw) {
            return owned.castTo(dtype);
        }
    }

    private static Map<String, INDArray> feeds(Program program, DataType dtype, int phase) {
        Map<String, INDArray> result = new HashMap<>();
        result.put("x", values(dtype, program == Program.REDUCE ? new long[]{65537} : new long[]{5, 33}, phase, 3));
        if (program == Program.NORM) {
            result.put("gain", values(dtype, new long[]{33}, phase, 5));
            result.put("bias", values(dtype, new long[]{33}, phase, 9));
            result.put("grad", values(dtype, new long[]{5, 33}, phase, 13));
        }
        return result;
    }

    private static void updateFeeds(Map<String, INDArray> live, Program program, DataType dtype, int phase) {
        Map<String, INDArray> next = feeds(program, dtype, phase);
        try {
            // Keep the exact input buffers and shapes across replay; only values change.
            next.forEach((name, value) -> live.get(name).assign(value));
        } finally {
            closeArrays(next);
        }
    }

    private static Map<String, INDArray> oracle(Program program, DataType dtype, Map<String, INDArray> inputs) {
        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff nativeGraph = graph(program, dtype)) {
            // Only the separate oracle is eager. The lane plans remain enabled
            // throughout their warmup/capture/replay lifecycle.
            InferenceSession.setDynamicShapePlanEnabled(false);
            Map<String, INDArray> expected = new LinkedHashMap<>();
            nativeGraph.output(inputs, program.outputs).forEach((name, value) -> expected.put(name, value.dup('c')));
            return expected;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previous);
        }
    }

    private static void closeArrays(Map<String, INDArray> arrays) {
        arrays.values().forEach(INDArray::close);
    }

    private static void assertOutputs(Map<String, INDArray> expected, Map<String, INDArray> actual,
                                      DataType dtype, String context) {
        assertEquals(expected.keySet(), actual.keySet(), context + ": requested outputs");
        expected.forEach((name, value) -> {
            INDArray observed = actual.get(name);
            assertEquals(dtype, observed.dataType(), context + "/" + name + ": dtype");
            assertArrayEquals(value.shape(), observed.shape(), context + "/" + name + ": shape");
            KernelCatalogComparison.assertBitExact(context + "/" + name + ": native parity", value, observed);
        });
    }

    private static void select(SameDiff sd, String backend, String context) {
        DspHandle handle = sd.dsp();
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        handle.setBackendPriority(backend);
        assertTrue(handle.availableBackends().contains("\"" + backend + "\""),
                context + ": requested backend is not a CUDA candidate: " + handle.availableBackends());
        assertTrue(handle.numSegments() > 0, context + ": no segments");
        for (int s = 0; s < handle.numSegments(); ++s) {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, backend);
            handle.invalidateSegmentCache(s);
        }
    }

    private static int replayCount(DspHandle handle, String backend, String context) {
        int count = 0;
        for (int s = 0; s < handle.numSegments(); ++s) {
            assertFalse(handle.isSegmentCaptureFailed(s), context + ": capture failed for segment " + s);
            if (backend.equals(handle.segmentCompiledBackend(s))) count += handle.segmentReplayCount(s);
        }
        return count;
    }

    private static void requireReplay(SameDiff sd, Map<String, INDArray> inputs, Map<String, INDArray> expected,
                                      String backend, DataType dtype, Program program, String context) {
        DspHandle handle = sd.dsp();
        int before = replayCount(handle, backend, context);
        assertOutputs(expected, DspPlanCompilation.executeUntilLaneExecuted(handle,
                () -> sd.output(inputs, program.outputs), context), dtype, context + "/settled");
        for (int frame = 0; frame < 48 && replayCount(handle, backend, context) < before + 2; ++frame)
            assertOutputs(expected, sd.output(inputs, program.outputs), dtype, context + "/frame=" + frame);
        assertTrue(replayCount(handle, backend, context) >= before + 2,
                context + ": compiled/direct execution is not capture/replay proof: " + handle.planSummary());
        LaneUnderTest lane = backend.equals("NVRTC") ? LaneUnderTest.NVRTC : LaneUnderTest.PTX;
        String report = DspDiagnostics.getJsonReport();
        lane.assertEmittedInLane(handle, sd.getVariableOutputOp(program.outputs[0]).opName(), report, context);
        assertTrue(report.contains("JIT scratch prepared:"), context + ": no real scratch preparation witness");
        assertOutputs(expected, sd.output(inputs, program.outputs), dtype, context + "/sealed");
    }

    @ParameterizedTest(name = "{0}/{1}/{2}/scratch-capture-retirement")
    @MethodSource("scratchPrograms")
    void scratchSurvivesCaptureCacheRetirementAndPeerClose(String backend, DataType dtype, Program program) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "requires nd4j-cuda-12.9");
        Environment env = Nd4j.getEnvironment();
        boolean previousHelpers = env.helpersAllowed();
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Map<String, INDArray> firstFeeds = feeds(program, dtype, 0);
        Map<String, INDArray> peerFeeds = feeds(program, dtype, 1);
        SameDiff first = null;
        SameDiff peer = null;
        env.allowHelpers(false);
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.MEMORY | DspDiagnostics.JIT)) {
            DspDiagnostics.clear();
            LaneUnderTest lane = backend.equals("NVRTC") ? LaneUnderTest.NVRTC : LaneUnderTest.PTX;
            assertEquals("CENTRAL_TYPED_ADMISSION", lane.coverageVerdict(program.row, dtype),
                    backend + "/" + program.row + ": scratch test requires actual emission, never native supply");
            first = graph(program, dtype);
            peer = graph(program, dtype);
            first.setDspAutoCompileEnabled(true);
            first.setDspNativeAutoCompileEnabled(true);
            peer.setDspAutoCompileEnabled(true);
            peer.setDspNativeAutoCompileEnabled(true);
            InferenceSession.setDynamicShapePlanEnabled(true);
            first.output(firstFeeds, program.outputs);
            peer.output(peerFeeds, program.outputs);
            select(first, backend, "first");
            select(peer, backend, "peer");
            assertNotEquals(first.dsp().getNativePlanHandle().address(), peer.dsp().getNativePlanHandle().address(),
                    "the two replay owners must be distinct live native plans");
            Map<String, INDArray> expected = oracle(program, dtype, firstFeeds);
            Map<String, INDArray> peerExpected = oracle(program, dtype, peerFeeds);
            try {
                requireReplay(first, firstFeeds, expected, backend, dtype, program, "first capture");
                requireReplay(peer, peerFeeds, peerExpected, backend, dtype, program, "peer capture");
                peer.close();
                peer = null;
                assertTrue(DspDiagnostics.getJsonReport().contains("JIT scratch retirement queued:"),
                        "peer close must retire its prepared scratch through the captured module owner");
                requireReplay(first, firstFeeds, expected, backend, dtype, program, "surviving owner");
            } finally {
                closeArrays(expected);
                closeArrays(peerExpected);
            }
            updateFeeds(firstFeeds, program, dtype, 2);
            Map<String, INDArray> liveExpected = oracle(program, dtype, firstFeeds);
            try {
                requireReplay(first, firstFeeds, liveExpected, backend, dtype, program, "live values, stable pointers");
            } finally {
                closeArrays(liveExpected);
            }
            // Deliberate retirement at a test boundary, not a production cache
            // clear used to conceal replay bugs. Exercise repeated rebuilds.
            for (int generation = 3; generation < 5; ++generation) {
                first.dsp().invalidateBackendCaches(backend);
                updateFeeds(firstFeeds, program, dtype, generation);
                Map<String, INDArray> refreshed = oracle(program, dtype, firstFeeds);
                try {
                    requireReplay(first, firstFeeds, refreshed, backend, dtype, program,
                            "cache retirement=" + generation);
                } finally {
                    closeArrays(refreshed);
                }
            }
        } finally {
            if (peer != null) peer.close();
            if (first != null) first.close();
            closeArrays(firstFeeds);
            closeArrays(peerFeeds);
            env.allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
