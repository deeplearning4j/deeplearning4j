/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.util.ArrayList;
import java.util.Map;
import java.util.stream.Stream;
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
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Behavioral dtype-admission contract for the CUDA NVRTC and PTX graph backends.
 *
 * <p>Every assertion here is driven through the running SameDiff graph and the compilation
 * audit / diagnostics JSON a real execution produces -- never through reading NvrtcGraphBackend.cu,
 * PtxGraphBackend.cu or JitGraphBackendCommon.cu source text. Source-text assertions break on every
 * internal refactor and prove nothing about runtime behavior; the backend/category fields asserted
 * below (segmentCompiledBackend, the compilation audit JSON, and the diagnostics event "category"
 * field) are the stable, already-public surface these backends commit to.</p>
 *
 * <p>CUDA-only: Vulkan has no NVRTC/PTX compiler (it compiles segments to SPIR-V under
 * GraphExecutionMode.VULKAN, checked separately by the Vulkan backend tests).</p>
 */
@Tag("dsp")
class JitGraphBackendPrecisionAdmissionTest {
    private static final String CUDA_JIT_ONLY =
            "NVRTC_JIT and PTX_JIT are CUDA graph backends (NvrtcGraphBackend / PtxGraphBackend)";

    private enum Binding { INPUT, INTERMEDIATE, OUTPUT }

    static Stream<GraphExecutionMode> modes() {
        return Stream.of(GraphExecutionMode.NVRTC_JIT, GraphExecutionMode.PTX_JIT);
    }

    /**
     * Float-family storage plus BOOL. Paired with every Binding position so the BOOL truthy-store narrow destination (OUTPUT, and the
     * narrow-then-rewiden round trip at INTERMEDIATE) is exercised through the compiled segment, not
     * just the plain widen-at-INPUT case (ADR-0141: the FLOAT -> BOOL narrow boundary is "x != 0,
     * NaN -> 1", never a numeric conversion).
     */
    static Stream<Arguments> admittedDtypes() {
        return modes().flatMap(mode -> Stream.of(DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE, DataType.BOOL)
                .flatMap(type -> Stream.of(Binding.values()).map(binding -> Arguments.of(mode, type, binding))));
    }

    /**
     * Integer storage (ADR-0141): INT8..UINT64 round-trip through a FLOAT-compute segment at a
     * cast boundary via the lanes' WIDEN/NARROW translations (nvWiden/nvNarrow, ptxWiden/ptxNarrow)
     * rather than throwing. Exercised at every Binding position so the widen (INPUT: int storage ->
     * FLOAT compute), narrow (OUTPUT: FLOAT compute -> int storage), and round-trip (INTERMEDIATE:
     * narrow then re-widen mid-segment) paths all match native bit for bit.
     */
    static Stream<Arguments> admittedIntDtypes() {
        return modes().flatMap(mode -> Stream.of(DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16,
                        DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64)
                .flatMap(type -> Stream.of(Binding.values()).map(binding -> Arguments.of(mode, type, binding))));
    }

    private static String backend(GraphExecutionMode mode) {
        return mode == GraphExecutionMode.NVRTC_JIT ? "NVRTC" : "PTX";
    }

    private static SameDiff graph(GraphExecutionMode mode, DataType type, Binding binding) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", binding == Binding.INPUT ? type : DataType.FLOAT, 32);
        SDVariable value = binding == Binding.INPUT && type != DataType.FLOAT
                ? x.castTo("inputFloat", DataType.FLOAT) : x;
        // Enough pointwise slots to exercise compilation rather than a small native-only segment.
        for (int i = 0; i < 12; i++) {
            value = sd.math().neg("neg" + i, value);
            if (i == 5 && binding == Binding.INTERMEDIATE) {
                value = value.castTo("narrowIntermediate", type).castTo("floatIntermediate", DataType.FLOAT);
            }
        }
        if (binding == Binding.OUTPUT) value = value.castTo("typedOutput", type);
        sd.identity("out", value);
        // Deliberately unrelated model tensor: its dtype is not this segment's contract.
        sd.constant("unrelatedBool", Nd4j.zeros(DataType.BOOL, 7));
        sd.setOutputs("out");
        sd.setGraphExecutionMode(mode);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        return sd;
    }

    private static LaneUnderTest lane(GraphExecutionMode mode) {
        return mode == GraphExecutionMode.NVRTC_JIT ? LaneUnderTest.NVRTC : LaneUnderTest.PTX;
    }

    /**
     * Twelve negations is an exact identity in IEEE float (sign flip only, no rounding, 12 is even).
     * Every segment the forced lane compiled must be a clean, capturable, executed compile; the
     * FLOAT negation chain is held to the central registry's verdict for its row (EMIT: compiled in
     * the lane's body, never a host fallback; DECLINE: not compiled by the lane).
     */
    private static INDArray runAndAssertCompiled(GraphExecutionMode mode, DataType type, Binding binding,
                                                  INDArray input) {
        try (SameDiff sd = graph(mode, type, binding);
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.COMPILE | DspDiagnostics.JIT)) {
            DspDiagnostics.clear();
            INDArray actual = null;
            for (int step = 0; step < 8; step++) {
                actual = sd.output(Map.of("x", input), "out").get("out");
            }
            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled());
            assertTrue(handle.numSegments() > 0);
            for (int i = 0; i < handle.numSegments(); i++) {
                if (handle.segmentCompiledBackend(i).contains(backend(mode))) {
                    String audit = handle.segmentCompilationAudit(i);
                    JsonObject segment = new JsonParser().parse(audit).getAsJsonObject();
                    assertFalse(segment.get("compilationFailed").getAsBoolean(), audit);
                    assertTrue(segment.get("compiledByBackend").getAsString().contains(backend(mode)), audit);
                    assertTrue(segment.get("capturable").getAsBoolean(), audit);
                    assertTrue(segment.get("executionCount").getAsInt() >= 1, audit);
                }
            }
            LaneUnderTest lane = lane(mode);
            String negation = sd.getVariableOutputOp("neg0").opName();
            String verdict = lane.coverageVerdict(LaneOp.NEG.spec, DataType.FLOAT);
            lane.assertCoverageVerdict(handle, negation, verdict, null, new ArrayList<>(),
                    DspDiagnostics.getJsonReport(), lane.coverageContext(type + "/" + binding, LaneOp.NEG.spec,
                            DataType.FLOAT, verdict));
            // Detach from sd's execution-scoped workspace before it closes below: the caller compares
            // this array after this try-with-resources block exits (see AGENTS.md's CUDA-view-dup rule).
            return actual.dup();
        }
    }

    @ParameterizedTest
    @MethodSource("modes")
    void floatCompilesAndReplaysWithUnrelatedBooleanModelTensor(GraphExecutionMode mode) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), CUDA_JIT_ONLY);
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (INDArray input = Nd4j.ones(DataType.FLOAT, 32)) {
            input.assign(3);
            INDArray actual = runAndAssertCompiled(mode, DataType.FLOAT, Binding.INPUT, input);
            KernelCatalogComparison.assertBitExact("Twelve negations must preserve the input", input, actual);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    @ParameterizedTest(name = "{0}-{1}-{2}")
    @MethodSource("admittedDtypes")
    void admittedStorageCompilesAndMatchesNativeBitExact(GraphExecutionMode mode, DataType type, Binding binding) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), CUDA_JIT_ONLY);
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (INDArray input = Nd4j.ones(binding == Binding.INPUT ? type : DataType.FLOAT, 32)) {
            // Forced NVRTC_JIT or PTX_JIT run, held to the central registry's verdict.
            INDArray jitActual = runAndAssertCompiled(mode, type, binding, input);

            // Independent native reference: same graph, SLOT_BY_SLOT forces every op native.
            INDArray nativeExpected;
            try (SameDiff nativeSd = graph(GraphExecutionMode.SLOT_BY_SLOT, type, binding)) {
                nativeExpected = nativeSd.output(Map.of("x", input), "out").get("out").dup();
            }

            assertArrayEquals(nativeExpected.dup().data().asFloat(), jitActual.dup().data().asFloat(),
                    backend(mode) + " JIT output for dtype=" + type + " binding=" + binding
                            + " must be raw-bit identical to native");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    @ParameterizedTest(name = "{0}-{1}-{2}")
    @MethodSource("admittedIntDtypes")
    void admittedIntStorageCompilesAndMatchesNativeBitExact(GraphExecutionMode mode, DataType type,
                                                              Binding binding) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), CUDA_JIT_ONLY);
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (INDArray input = Nd4j.ones(binding == Binding.INPUT ? type : DataType.FLOAT, 32)) {
            // Forced NVRTC_JIT or PTX_JIT run, held to the central registry's verdict.
            INDArray jitActual = runAndAssertCompiled(mode, type, binding, input);

            // Independent native reference: same graph, SLOT_BY_SLOT forces every op native.
            INDArray nativeExpected;
            try (SameDiff nativeSd = graph(GraphExecutionMode.SLOT_BY_SLOT, type, binding)) {
                nativeExpected = nativeSd.output(Map.of("x", input), "out").get("out").dup();
            }

            assertArrayEquals(nativeExpected.dup().data().asFloat(), jitActual.dup().data().asFloat(),
                    backend(mode) + " JIT output for dtype=" + type + " binding=" + binding
                            + " must be raw-bit identical to native");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }
}
