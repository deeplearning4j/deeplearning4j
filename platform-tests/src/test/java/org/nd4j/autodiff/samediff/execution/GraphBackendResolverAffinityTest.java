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
package org.nd4j.autodiff.samediff.execution;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The GEM_AUTO CPU graph-backend resolver must rank candidates by chip/vendor affinity, not
 * merely by "is it linked." {@code MlxGraphBackend::resolutionPriority} must not return a flat
 * 700 for GEM_AUTO/GEM_PORTABLE_REPLAY on every host: a flat priority would let the portable
 * MLX CPU wrapper unconditionally outrank every chip-native CPU backend (OpenVINO 600, oneDNN
 * 500, ACL 400) on plain x86 Linux merely because it happens to link. This test covers both
 * halves of {@code MlxGraphBackend::resolutionPriority}'s chip-affinity gate, driven by
 * {@code GraphBackendCostModel::hostIsAppleSiliconChip()}:
 *
 * <ul>
 *   <li>Runtime, on whichever host actually runs this suite: plain {@code GraphExecutionMode.AUTO}
 *       over a representative 2-op FLOAT CPU graph must never resolve any segment to
 *       "MLX Apple Silicon" unless that host actually looks like Apple Silicon
 *       ({@link #hostLooksLikeAppleSilicon()}, a test-only platform sniff independent of the
 *       production check it is exercising). Mirrors {@code GraphBackendAutoSelectionUnchangedTest}
 *       in this same package.</li>
 *   <li>Runtime: an explicit {@code GraphExecutionMode.MLX} pin still resolves to MLX regardless
 *       of chip -- the chip-affinity change only touches the GEM_AUTO/GEM_PORTABLE_REPLAY branch of
 *       {@code resolutionPriority}, never the explicit-pin branch (explicit pins are admission
 *       contracts, not ranking hints).</li>
 *   <li>Source-lint (same {@code read()}/{@code repoRoot()} technique as the existing
 *       {@code GraphBackendCostModelStage1Test} in {@code org.nd4j.dsp.model} -- there is no
 *       runtime host-capability stub for chip ISA, and adding one would be a new configuration
 *       surface outside this test's purpose): for a stubbed Apple-Silicon capability set, MLX's
 *       resolutionPriority must outrank every other CPU backend's own default-AUTO priority; for a
 *       stubbed x86/ARM capability set, it must not.</li>
 * </ul>
 */
class GraphBackendResolverAffinityTest {

    private static final String MLX_BACKEND_NAME = "MLX Apple Silicon";

    // ── Source-lint helpers (mirrors GraphBackendCostModelStage1Test's read()/repoRoot()) ──

    private static Path repoRoot() {
        return Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
    }

    private static String read(String relativePath) throws Exception {
        return Files.readString(repoRoot().resolve(relativePath));
    }

    /**
     * Slices the body of the first function starting at {@code cpp.indexOf(signature)} up to
     * that function's first closing brace. Every resolutionPriority() under test here has no
     * nested braces in its body, so the first "}" after the signature is always that function's
     * own closing brace (same assumption GraphBackendCostModelStage1Test makes for
     * clearsProfitabilityFloor).
     */
    private static String functionBody(String cpp, String signature) {
        int fn = cpp.indexOf(signature);
        assertTrue(fn >= 0, signature + " must be defined");
        int fnEnd = cpp.indexOf("}", fn);
        return cpp.substring(fn, fnEnd);
    }

    /**
     * Parses a {@code ... GraphExecutionMode::<explicitMode> ? <explicitPriority> : <defaultPriority>}
     * ternary out of the named backend's resolutionPriority() body, asserts its explicit-pin
     * priority is unchanged, and returns its default-AUTO priority.
     */
    private static int defaultAutoPriority(String relativePath, String signature, String explicitMode,
                                            int expectedExplicitPriority) throws Exception {
        String body = functionBody(read(relativePath), signature);
        Matcher m = Pattern.compile(
                "GraphExecutionMode::" + Pattern.quote(explicitMode) + "\\s*\\?\\s*(\\d+)\\s*:\\s*(\\d+)")
                .matcher(body);
        assertTrue(m.find(), signature + " must contain `GraphExecutionMode::" + explicitMode
                + " ? explicit : default`; got: " + body);
        assertEquals(expectedExplicitPriority, Integer.parseInt(m.group(1)),
                signature + "'s explicit-pin priority must stay unchanged by this task");
        return Integer.parseInt(m.group(2));
    }

    // ── Source-lint: expected AUTO order per stubbed host-capability set ──

    @Tag("source-lint")
    @Test
    void mlxOutranksEveryCpuNativeBackendOnStubbedAppleSiliconCapabilitySet() throws Exception {
        String mlxBody = functionBody(read("libnd4j/include/graph/cpu/MlxGraphBackend.cpp"),
                "int MlxGraphBackend::resolutionPriority(");
        assertTrue(mlxBody.contains("hostIsAppleSiliconChip() ? 700 : 50"),
                "MlxGraphBackend::resolutionPriority's GEM_AUTO/GEM_PORTABLE_REPLAY branch must be "
                        + "gated on GraphBackendCostModel::hostIsAppleSiliconChip(); got: " + mlxBody);
        assertTrue(Pattern.compile(
                        "if\\s*\\(\\s*request\\.executionMode\\s*==\\s*GraphExecutionMode::GEM_MLX"
                                + "(?:\\s*\\|\\|\\s*request\\.executionMode\\s*==\\s*GraphExecutionMode::GEM_METAL)?"
                                + "\\s*\\)\\s*return\\s+1000;")
                        .matcher(mlxBody).find(),
                "explicit GEM_MLX pin priority must stay unchanged by this task; got: " + mlxBody);

        int oneDnn = defaultAutoPriority("libnd4j/include/graph/cpu/OneDnnGraphBackend.cpp",
                "int OneDnnGraphBackend::resolutionPriority(", "GEM_ONEDNN", 1000);
        int openVino = defaultAutoPriority("libnd4j/include/graph/cpu/OpenVinoGraphBackend.cpp",
                "int OpenVinoGraphBackend::resolutionPriority(", "GEM_OPENVINO", 1000);
        int acl = defaultAutoPriority("libnd4j/include/graph/cpu/AclGraphBackend.cpp",
                "int AclGraphBackend::resolutionPriority(", "GEM_ARM_HYBRID", 900);

        // Stubbed Apple-Silicon capability set: hostIsAppleSiliconChip() would return true there,
        // taking MLX's 700 branch. MLX is chip-native to Apple Silicon (Metal/unified memory), so
        // it must keep top AUTO rank over every other CPU backend's own default-AUTO priority.
        int mlxOnApple = 700;
        assertTrue(mlxOnApple > oneDnn, "MLX (" + mlxOnApple + ") must outrank oneDNN (" + oneDnn + ") on Apple Silicon");
        assertTrue(mlxOnApple > openVino, "MLX (" + mlxOnApple + ") must outrank OpenVINO (" + openVino + ") on Apple Silicon");
        assertTrue(mlxOnApple > acl, "MLX (" + mlxOnApple + ") must outrank ACL (" + acl + ") on Apple Silicon");
    }

    @Tag("source-lint")
    @Test
    void mlxDoesNotOutrankCpuNativeBackendsOnStubbedX86CapabilitySetByDefault() throws Exception {
        int oneDnn = defaultAutoPriority("libnd4j/include/graph/cpu/OneDnnGraphBackend.cpp",
                "int OneDnnGraphBackend::resolutionPriority(", "GEM_ONEDNN", 1000);
        int openVino = defaultAutoPriority("libnd4j/include/graph/cpu/OpenVinoGraphBackend.cpp",
                "int OpenVinoGraphBackend::resolutionPriority(", "GEM_OPENVINO", 1000);
        int acl = defaultAutoPriority("libnd4j/include/graph/cpu/AclGraphBackend.cpp",
                "int AclGraphBackend::resolutionPriority(", "GEM_ARM_HYBRID", 900);

        // Stubbed x86 (or non-Apple ARM) capability set: hostIsAppleSiliconChip() would return
        // false there, taking MLX's 50 branch, so MLX must not outrank OpenVINO 600 / oneDNN 500 /
        // ACL 400 there merely because it happens to be linked, not because it is chip-native
        // there.
        int mlxOnX86 = 50;
        assertTrue(mlxOnX86 < oneDnn, "MLX (" + mlxOnX86 + ") must not outrank oneDNN (" + oneDnn + ") on x86 by default");
        assertTrue(mlxOnX86 < openVino, "MLX (" + mlxOnX86 + ") must not outrank OpenVINO (" + openVino + ") on x86 by default");
        assertTrue(mlxOnX86 < acl, "MLX (" + mlxOnX86 + ") must not outrank ACL (" + acl + ") on x86 by default");
    }

    // ── Runtime: actual host, plain AUTO ──

    @Test
    void autoNeverPicksMlxOnThisHostUnlessItIsActuallyAppleSilicon() {
        try (SameDiff sd = SameDiff.create()) {
            // Two-op chain: GraphBackendCostModel::clearsProfitabilityFloor requires segSize >= 2
            // (or a singleton RNG op) before any CPU graph backend will even compete for a segment.
            SDVariable input = sd.placeHolder("input", DataType.FLOAT, 1, 4);
            input.add(1.0).mul(2.0).rename("out");

            GraphExecutionMode effective = sd.compileNativeDynamicShapePlan(
                    Collections.singletonList("out"), GraphExecutionMode.AUTO, true);
            assertNotNull(effective, "AUTO must reach the native plan and resolve to some mode");

            // compileNativeDynamicShapePlan serializes the plan only; the native plan handle and
            // resolved segments are created on the first execution (mirrors GraphBackendAutoSelectionUnchangedTest).
            sd.output(Collections.singletonMap("input", Nd4j.ones(DataType.FLOAT, 1, 4)), "out");

            DspHandle handle = new DspHandle(sd);
            assertTrue(handle.isCompiled(), "compileNativeDynamicShapePlan must produce a native plan handle");

            boolean hostIsAppleSilicon = hostLooksLikeAppleSilicon();
            int numSegments = handle.numSegments();
            for (int i = 0; i < numSegments; i++) {
                String backend = handle.segmentCompiledBackend(i);
                if (!hostIsAppleSilicon) {
                    assertFalse(MLX_BACKEND_NAME.equals(backend),
                            "segment " + i + " resolved to " + MLX_BACKEND_NAME + " under plain AUTO on a "
                                    + "non-Apple-Silicon host -- the portable MLX CPU wrapper must not "
                                    + "outrank chip-native CPU backends merely because it is linked");
                }
            }
        }
    }

    // ── Runtime: explicit pin is honored regardless of chip ──

    @Test
    void explicitMlxPinIsHonoredRegardlessOfChipAffinity() {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable input = sd.placeHolder("input", DataType.FLOAT, 1, 4);
            input.add(1.0).mul(2.0).rename("out");

            GraphExecutionMode effective = sd.compileNativeDynamicShapePlan(
                    Collections.singletonList("out"), GraphExecutionMode.MLX, true);
            assertNotNull(effective, "explicit MLX pin must reach the native plan");

            DspHandle handle = new DspHandle(sd);
            Assumptions.assumeTrue(handle.isCompiled(),
                    "MLX backend not compiled into this build; explicit-pin coverage is moot here");

            int numSegments = handle.numSegments();
            assertTrue(numSegments > 0, "explicit MLX pin must produce at least one segment");
            for (int i = 0; i < numSegments; i++) {
                assertEquals(MLX_BACKEND_NAME, handle.segmentCompiledBackend(i),
                        "segment " + i + " must honor the explicit GEM_MLX pin regardless of chip affinity "
                                + "-- the chip-affinity change in MlxGraphBackend::resolutionPriority only "
                                + "touches the GEM_AUTO/GEM_PORTABLE_REPLAY branch");
            }
        }
    }

    /**
     * Test-only platform sniff, intentionally independent of the production
     * {@code GraphBackendCostModel::hostIsAppleSiliconChip()} it is checking (so this test cannot
     * pass merely by agreeing with itself). {@code os.name}/{@code os.arch} are standard JVM
     * system properties, not a project-defined environment-variable gate.
     */
    private static boolean hostLooksLikeAppleSilicon() {
        String osName = System.getProperty("os.name", "");
        String osArch = System.getProperty("os.arch", "");
        return osName.toLowerCase().contains("mac") && (osArch.contains("aarch64") || osArch.contains("arm"));
    }
}
