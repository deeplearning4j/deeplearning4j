/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.optraits;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The GPU JIT text lanes' compile settings, as source identities (the gpu-lane-evaluator unit's central option
 * set). Native CUDA is built with {@code --fmad=false} (CudaConfiguration.cmake) and no
 * {@code --use_fast_math}, no {@code -ftz}, no {@code -prec-*} flags, so its transcendentals evaluate with
 * IEEE-precise division and square root, no denormal flushing and separate multiply and add roundings. The
 * central definition {@code jitAppendIeeeCompileOptions} (JitGraphBackendCommon.cu) states exactly that flag set,
 * and every JIT compile path routes through it. The census's
 * {@code ENGINE_TRANSCENDENTAL_EVALUATOR} lines read the lanes' registered evaluator, so it must be registered
 * where the lane's transcendental leaves actually evaluate with it.
 *
 * <p>This is not execution evidence: the numerics the flags produce are held by the lane parity sweeps on a CUDA
 * artifact (the gpu-lane-evaluator report's post-build commands).
 */
@Tag(TagNames.BACKEND_FREE)
class GpuLaneCompileOptionsSourceTest {

    private static final String JIT_COMMON_CU = "graph/gpu/JitGraphBackendCommon.cu";
    private static final String JIT_COMMON_H = "graph/gpu/JitGraphBackendCommon.h";
    private static final String NVRTC_BACKEND_CU = "graph/gpu/NvrtcGraphBackend.cu";
    private static final String PTX_LIBM_CU = "graph/gpu/PtxLibmModule.cu";
    private static final String JIT_SIMT_LANE_H = "graph/gpu/JitSimtLane.h";
    private static final String TRITON_LANE_CPP = "graph/gpu/TritonKernelExprLane.cpp";
    private static final String CMAKE = "libnd4j/cmake/CudaConfiguration.cmake";

    private static Path root() {
        Path path = Path.of("").toAbsolutePath();
        while (path != null) {
            if (Files.isDirectory(path.resolve("libnd4j/include/ops/declarable"))) return path;
            path = path.getParent();
        }
        throw new AssertionError("Run from the DL4J checkout/platform-tests");
    }

    /** Raw text of one source file, relative to libnd4j/include (or the repo root for the CMake file). */
    private static String rawSource(String relative) throws IOException {
        Path path = relative.endsWith(".cmake") ? root().resolve(relative)
                : root().resolve("libnd4j/include").resolve(relative);
        return new String(Files.readAllBytes(path), StandardCharsets.ISO_8859_1);
    }

    /** One source file, comment-free code, relative to libnd4j/include (or the repo root for the CMake file). */
    private static String source(String relative) throws IOException {
        return rawSource(relative).replaceAll("//[^\n]*", "").replaceAll("/\\*.*?\\*/", " ");
    }

    /** Every non-empty occurrence of {@code pattern} in the compacted code. */
    private static int count(String code, Pattern pattern) {
        Matcher matcher = pattern.matcher(code.replaceAll("\\s+", ""));
        int found = 0;
        while (matcher.find()) found++;
        return found;
    }

    /** The one central NVRTC/JIT option list states native's exact numerics flags, and nothing numeric besides. */
    @Test
    void theCentralIeeeOptionListIsNativesFlagSet() throws IOException {
        String code = source(JIT_COMMON_CU);
        assertTrue(code.contains("void jitAppendIeeeCompileOptions"),
                JIT_COMMON_CU + " declares jitAppendIeeeCompileOptions");
        assertTrue(code.contains("--ftz=false"), "no denormal flushing");
        assertTrue(code.contains("--prec-div=true"), "IEEE-precise division");
        assertTrue(code.contains("--prec-sqrt=true"), "IEEE-precise square root");
        assertTrue(code.contains("--fmad=false"), "separate multiply and add roundings");
        // No fast-math or flush-to-zero switch may appear anywhere in the central definition.
        assertEquals(0, count(code, Pattern.compile("--use_fast_math|use_fast_math")),
                "the JIT lanes never compile with fast math");
        assertEquals(1, count(code, Pattern.compile("--ftz=false")), "the ftz flag appears once, in the central list");
    }

    /** Every JIT compile path routes through the central list; none builds its own numeric option strings. */
    @Test
    void everyJitCompilePathRoutesThroughTheCentralList() throws IOException {
        for (String file : new String[] {NVRTC_BACKEND_CU, PTX_LIBM_CU}) {
            String code = source(file);
            assertTrue(code.contains("jitAppendIeeeCompileOptions"),
                    file + " compiles through jitAppendIeeeCompileOptions");
            // A numeric flag spelled beside the call would be a bypass of the central definition.
            assertEquals(0, count(code, Pattern.compile("\"--fmad=false\"|\"--ftz=false\"|\"--prec-div=true\"|\"--prec-sqrt=true\"")),
                    file + " states no numeric NVRTC flag of its own");
        }
        assertTrue(source(JIT_COMMON_H).contains("jitAppendIeeeCompileOptions"),
                JIT_COMMON_H + " declares the central list for both lanes");
    }

    /** Native's own CUDA build carries the mirrored flag: the central list's --fmad=false is not a lane-only claim. */
    @Test
    void nativeCudaBuildCarriesTheMirroredFmadFlag() throws IOException {
        String cmake = source(CMAKE);
        assertTrue(cmake.contains("--fmad=false"),
                CMAKE + " builds native CUDA with --fmad=false (the central list mirrors it)");
    }

    /** The three GPU lanes register CUDA_LIBDEVICE: the census's ENGINE_TRANSCENDENTAL_EVALUATOR source. */
    @Test
    void theGpuLanesRegisterTheirTranscendentalEvaluator() throws IOException {
        String jitLane = source(JIT_SIMT_LANE_H);
        assertTrue(jitLane.contains("withTranscendentalEvaluator"),
                JIT_SIMT_LANE_H + " registers the evaluator");
        assertTrue(jitLane.contains("CUDA_LIBDEVICE"),
                JIT_SIMT_LANE_H + " registers CUDA_LIBDEVICE for both JIT text lanes (NVRTC, PTX)");
        String triton = source(TRITON_LANE_CPP);
        assertTrue(triton.contains("withTranscendentalEvaluator"),
                TRITON_LANE_CPP + " registers the evaluator");
        assertTrue(triton.contains("CUDA_LIBDEVICE"),
                TRITON_LANE_CPP + " registers CUDA_LIBDEVICE (the NVIDIA target's linked libdevice)");
        // The separately-rounded primitives are the explicit __nv_*_rn libdevice calls: the Triton FMA note.
        assertTrue(triton.contains("TritonReproducibleArithmetic"),
                TRITON_LANE_CPP + " routes its separately-rounded arithmetic through TritonReproducibleArithmetic");
    }

    /** Triton's pipeline sets no denormal-flush flag native does not: the nvvm-reflect-ftz note is stated where
     *  the pipeline is built. */
    @Test
    void tritonStatesItsFtzPosture() throws IOException {
        String triton = rawSource(TRITON_LANE_CPP);
        assertTrue(triton.contains("nvvm-reflect-ftz") || triton.contains("reflect-ftz"),
                TRITON_LANE_CPP + " states its ftz posture (no nvvm-reflect-ftz: ex2.approx.f32 flushes nothing)");
    }
}
