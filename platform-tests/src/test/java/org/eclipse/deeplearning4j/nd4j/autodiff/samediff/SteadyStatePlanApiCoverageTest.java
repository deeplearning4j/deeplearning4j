/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Source coverage for every preset (all rows, no native load), plus a live call into the steady-state
 * entry of every NativeOps binding already loaded in this JVM.
 */
class SteadyStatePlanApiCoverageTest {
    private static final String BACKENDS = "nd4j/nd4j-backends/nd4j-backend-impls/";
    private static final String STEADY_STATE_DECLARATION =
            "@Override public native int executeSteadyStatePlan(@Cast(\"sd::Pointer\") Pointer planHandle, "
                    + "org.nd4j.nativeblas.OpaqueContext opContext, @Cast(\"sd::Pointer\") Pointer stream);";
    private static final String[][] BACKEND_ROWS = {
        {"native", "cpu", "Cpu", "org.nd4j.linalg.cpu.nativecpu.bindings.Nd4jCpu", "cpu/NativeOps_dsp.cpp"},
        {"cuda", "cuda", "Cuda", "org.nd4j.linalg.jcublas.bindings.Nd4jCuda", "cuda/NativeOps_dsp.cu"},
        {"minimizer", "minimal", "Minimal", "org.nd4j.linalg.minimal.bindings.Nd4jMinimal", "cpu/NativeOps_dsp.cpp"},
        {"tpu", "tpu", "Tpu", "org.nd4j.linalg.jtpu.bindings.Nd4jTpu", "cpu/NativeOps_dsp.cpp"},
        {"vulkan", "vulkan", "Vulkan", "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan", "vulkan/NativeOps_dsp_plan.cpp"},
        {"metal", "metal", "Metal", "org.nd4j.linalg.metal.bindings.Nd4jMetal", "cpu/NativeOps_dsp.cpp"},
        {"hexagon", "hexagon", "Hexagon", "org.nd4j.linalg.hexagon.bindings.Nd4jHexagon", "cpu/NativeOps_dsp.cpp"}
    };

    static Stream<Arguments> backends() {
        return Stream.of(BACKEND_ROWS).map(row -> Arguments.of((Object[]) row));
    }

    private static Path root() {
        for (Path path = Path.of("").toAbsolutePath(); path != null; path = path.getParent()) {
            if (Files.isDirectory(path.resolve("libnd4j/include/legacy"))) return path;
        }
        throw new AssertionError("Run source coverage from the deeplearning4j checkout/platform-tests");
    }

    private static String source(String path) throws IOException {
        return Files.readString(root().resolve(path));
    }

    private static String presetPath(String module, String pkg, String name) {
        return BACKENDS + "nd4j-" + module + "-preset/src/main/java/org/nd4j/presets/"
                + pkg + "/Nd4j" + name + "Presets.java";
    }

    @ParameterizedTest(name = "{2}: preset and native owner")
    @MethodSource("backends")
    void everyNativeOpsPresetExposesSteadyState(String module, String pkg, String name,
                                               String binding, String owner) throws IOException {
        String preset = source(presetPath(module, pkg, name));
        assertTrue(preset.contains("\"" + binding + "\""), name);
        assertTrue(preset.contains("\"dsp/NativeOpsDsp.h\""), name);
        assertFalse(preset.contains("new Info(\"executeSteadyStatePlan\").skip()"), name);
        String mappings = preset;
        if (name.equals("Minimal")) {
            assertTrue(preset.contains("extends Nd4jCpuPresets"));
            assertTrue(preset.contains("super.map(infoMap)"));
            mappings = source(presetPath("native", "cpu", "Cpu"));
        }
        assertTrue(mappings.contains("new Info(\"executeSteadyStatePlan\").javaText("), name);
        assertFalse(mappings.contains("new Info(\"executeSteadyStatePlan\").objectify().annotations("), name);
        assertTrue(mappings.contains(STEADY_STATE_DECLARATION.replace("\"", "\\\"")), name);
        assertTrue(mappings.contains("new Info(\"OpaqueContext\").pointerTypes(\"org.nd4j.nativeblas.OpaqueContext\")")
                || (mappings.contains("\"OpaqueContext\"")
                        && mappings.contains("new Info(handle).pointerTypes(\"org.nd4j.nativeblas.\" + handle)")), name);
        assertTrue(mappings.contains("new Info(\"sd::Pointer\").cast().valueTypes(\"Pointer\")"), name);
        String helper = source(BACKENDS + "nd4j-" + module
                + "-preset/src/main/java/org/nd4j/presets/" + pkg + "/Nd4j" + name + "Helper.java");
        boolean implementsNativeOps = helper.contains("implements NativeOps");
        if (!implementsNativeOps && name.equals("Vulkan") && helper.contains("implements VulkanNativeOps")) {
            String vulkanOps = source(
                    "nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java/org/nd4j/nativeblas/VulkanNativeOps.java");
            implementsNativeOps = vulkanOps.contains("interface VulkanNativeOps extends NativeOps");
        }
        assertTrue(implementsNativeOps, name);
        String nativeSource = source("libnd4j/include/legacy/" + owner);
        assertTrue(nativeSource.contains("int executeSteadyStatePlan("), owner);
        assertTrue(nativeSource.contains("return executePlanContext(planHandle, opContext, stream, true);"), owner);
        assertTrue(nativeSource.contains("? plan->executeSteadyState("), owner);
        assertTrue(nativeSource.contains("resolveExecutionOutputCount(boundOutputCount)"), owner);
        assertTrue(nativeSource.contains("opContext->setOutputArray(i,"), owner);
    }

    /**
     * Run after JavaCPP parsing, before native builds/runtime tests. This checks only artifacts
     * whose generated source exists; the preset matrix covers absent artifacts, not hardware.
     * A documentation-only occurrence must never count as a generated method.
     */
    @Test
    void availableRegeneratedSourcesDeclareNativeInstanceOverride() throws IOException {
        int inspected = 0;
        for (String[] row : BACKEND_ROWS) {
            String module = row[0].equals("cuda") ? "cuda-backend-common" : row[0];
            Path generated = root().resolve(BACKENDS + "nd4j-" + module + "/src/main/java/"
                    + row[3].replace('.', '/') + ".java");
            if (!Files.exists(generated)) continue;
            String declarations = Files.readString(generated)
                    .replaceAll("(?s)/\\*.*?\\*/|//[^\\r\\n]*", " ")
                    .replaceAll("\\s+", " ");
            assertTrue(declarations.contains(STEADY_STATE_DECLARATION),
                    generated + ": regenerate bindings; documentation is not a native declaration");
            assertEquals(1, declarations.split("executeSteadyStatePlan\\s*\\(", -1).length - 1,
                    generated + ": expected exactly one native instance override");
            inspected++;
        }
        assertTrue(inspected > 0, "Generate bindings before running the source declaration guard");
        Path sdx = root().resolve(BACKENDS
                + "nd4j-sdx/src/main/java/org/nd4j/dsp/runtime/bindings/SdxNative.java");
        if (Files.exists(sdx)) {
            String declarations = Files.readString(sdx)
                    .replaceAll("(?s)/\\*.*?\\*/|//[^\\r\\n]*", " ")
                    .replaceAll("\\s+", " ");
            for (String suffix : new String[]{"", "Allocating"}) {
                // SDX has its own C ABI, not the NativeOps Pointer/OpaqueContext signature.
                String ordinary = "sdxRun" + suffix;
                Matcher declaration = Pattern.compile("public (?:static )?native [^;{}]*\\b"
                        + ordinary + "\\([^;{}]*\\);").matcher(declarations);
                assertTrue(declaration.find(), sdx + ": missing reference declaration " + ordinary);
                assertTrue(declarations.contains(declaration.group()
                                .replace(ordinary + "(", "sdxRunSteadyState" + suffix + "(")),
                        sdx + ": regenerate matching SDX steady-state C ABI declaration");
            }
        }
    }

    /**
     * Requires full CPU + bindings regeneration/install, then CUDA + bindings regeneration/install
     * when both artifacts are installed. Installing preset JARs alone cannot update this API.
     *
     * <p>The NativeOps interface default throws UnsupportedOperationException, so calling the entry
     * with a null plan proves the installed binding: only the real JNI override reaches the native
     * executePlanContext, which reports "executeSteadyStatePlan: null plan handle" with status 1
     * through the native error channel (cpu/NativeOps_dsp.cpp, cuda/NativeOps_dsp.cu,
     * vulkan/NativeOps_dsp_plan.cpp). An inherited default or a stale installed binding fails here.
     *
     * <p>Coverage boundary: only bindings already loaded in this JVM can be called. The active backend
     * ({@link Nd4j#getNativeOps()}) is always checked; when multi-backend mode is already enabled every
     * backend it loaded is checked too. Discovery is deliberately NOT triggered here, so no extra native
     * backend is loaded just for this check. BACKEND_ROWS whose binding is not loaded (for example
     * Minimal, Hexagon, Metal or TPU on a CUDA run, and Minimal/Hexagon which the multi-backend registry
     * never loads) are not dropped: their preset mapping, regenerated declaration and native owner are
     * still asserted by {@link #everyNativeOpsPresetExposesSteadyState} and
     * {@link #availableRegeneratedSourcesDeclareNativeInstanceOverride}.
     */
    @Test
    void loadedNativeOpsBindingsOverrideSteadyStateEntry() {
        Map<String, NativeOps> live = new LinkedHashMap<>();
        NativeOps active = Nd4j.getNativeOps();
        live.put(active.getClass().getName(), active);
        if (MultiBackendNativeOpsHolder.isMultiBackendEnabled()) {
            MultiBackendNativeOpsHolder holder = MultiBackendNativeOpsHolder.getInstance();
            for (DeviceType type : holder.getAvailableBackendTypes()) {
                NativeOps ops = holder.getOpsForDeviceType(type);
                live.putIfAbsent(ops.getClass().getName(), ops);
            }
        }

        for (Map.Entry<String, NativeOps> entry : live.entrySet()) {
            String binding = entry.getKey();
            NativeOps nativeOps = entry.getValue();
            nativeOps.clearLastError();
            try {
                int status = assertDoesNotThrow(() -> nativeOps.executeSteadyStatePlan(null, null, null),
                        "BINDING BLOCKER: " + binding
                                + " inherits NativeOps.executeSteadyStatePlan rather than a real native override. "
                                + "Regenerate and install the bindings so the JNI method reaches "
                                + "NativeDynamicShapePlan::executeSteadyState.");
                assertEquals(1, status, binding + ": native null-plan-handle status expected");
                String error = nativeOps.lastErrorMessage();
                assertTrue(error != null && error.contains("executeSteadyStatePlan: null plan handle"),
                        binding + ": JavaCPP native override required: expected the native "
                                + "null-plan-handle error, got " + error);
            } finally {
                nativeOps.clearLastError();
            }
        }
    }

    @Test
    void nativeOwnersAndSdxTransportRemainDistinct() throws IOException {
        String cmake = source("libnd4j/cmake/MainBuildFlow.cmake");
        assertTrue(cmake.contains("./include/legacy/cpu/*.cpp"));
        assertTrue(cmake.contains("./include/legacy/vulkan/*.cpp"));
        assertTrue(cmake.contains("./include/legacy/cuda/*.cu"));
        String vulkan = source("libnd4j/include/legacy/vulkan/NativeOps_dsp_plan.cpp");
        assertTrue(vulkan.contains("VulkanExecutionStreamGuard streamGuard(executionStream)"));
        assertTrue(vulkan.contains("executionStream->synchronize()"));
        String header = source("libnd4j/include/dsp/runtime/dsp_runtime_c.h");
        String runtime = source("libnd4j/include/legacy/impl/DspRuntimeC.cpp");
        for (String name : new String[]{"sdxRunSteadyState", "sdxRunSteadyStateAllocating"}) {
            assertTrue(header.contains("SDX_API sdx_status_t " + name + "("));
            assertTrue(runtime.contains("SDX_API sdx_status_t " + name + "("));
        }
        assertTrue(runtime.contains("? executeSteadyStatePlan(context->plan_handle, context->graph_context, execStream)"));
        assertTrue(runtime.contains("options, true, nullptr, true)"));
        assertTrue(runtime.contains("options, false, nullptr, true)"));
        String sdx = source(BACKENDS + "nd4j-sdx-preset/src/main/java/org/nd4j/dsp/runtime/presets/SdxRuntimePresets.java");
        assertTrue(sdx.contains("include = \"dsp/runtime/dsp_runtime_c.h\""));
        assertFalse(sdx.contains("NativeOpsDsp.h"));
        String liteRt = source(BACKENDS + "nd4j-sdx-preset/src/main/java/org/nd4j/dsp/runtime/presets/LiteRtLmPresets.java");
        assertTrue(liteRt.contains("include = \"c/engine.h\""));
        assertFalse(liteRt.contains("NativeOpsDsp.h"));
        String tokenizers = source("nd4j/nd4j-tokenizers/tokenizers-native-preset/src/main/java/org/eclipse/deeplearning4j/tokenizers/presets/TokenizersPresets.java");
        assertTrue(tokenizers.contains("\"tokenizers_c.h\""));
        assertFalse(tokenizers.contains("NativeOpsDsp.h"));
    }
}
