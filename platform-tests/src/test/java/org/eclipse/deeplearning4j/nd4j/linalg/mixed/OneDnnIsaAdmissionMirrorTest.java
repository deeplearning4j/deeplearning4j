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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.TranscendentalUlp;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

/**
 * The oneDNN and OpenVINO 16-bit compute admissions (libnd4j graph/kernelspec/OneDnnElements.h) are mirrors of the
 * vendors' own rules, evaluated by the inventory report at every named {@code dnnl_cpu_isa_t} level. This test holds
 * each mirror to a table transcribed by hand from the vendored source, so a mirror that drifts from its vendor, or a
 * vendor upgrade that moves the rule, fails here even though no host of this project runs most of those levels:
 * <ul>
 *   <li>oneDNN 3.8.1 {@code src/cpu/platform.cpp:109-170}: {@code has_data_type_support} admits bf16 on
 *       avx512_core or avx2_vnni_2 and f16 on avx512_core_fp16 or avx2_vnni_2; {@code has_training_support} admits
 *       bf16 on avx512_core and f16 on avx512_core_fp16. TRAINING is the data-and-training conjunction oneDNN Graph
 *       spells ({@code graph/backend/dnnl/platform.cpp:37-56}).</li>
 *   <li>OpenVINO 2026.0.0 {@code src/plugins/intel_cpu/src/utils/precision_support.cpp:16-45}
 *       ({@code hasHardwareSupport}): bf16 on avx512_core or avx2_vnni_2, f16 on avx512_core_fp16 or
 *       avx2_vnni_2.</li>
 * </ul>
 * Then this host: its answers must equal the table at its effective level, and on an AVX2 host (no avx2_vnni_2, no
 * AVX-512) every 16-bit answer stays false, as it was before the mirrors replaced the narrower gate.
 *
 * <p>The levels other than this host's are UNTESTED on real hardware here (ADR-0102 "oneDNN 16-bit ISA classes");
 * this test proves the admission rule, not the vendor arithmetic on those levels.
 */
class OneDnnIsaAdmissionMirrorTest {

    private static final Pattern ONEDNN_ROW = Pattern.compile(
            "^ONEDNN_ISA_ADMISSION (\\S+) (\\S+) (DATA_TYPE|TRAINING) ([01])$", Pattern.MULTILINE);
    private static final Pattern OPENVINO_ROW = Pattern.compile(
            "^OPENVINO_ISA_ADMISSION (\\S+) (\\S+) ([01])$", Pattern.MULTILINE);
    private static final Pattern ONEDNN_HOST = Pattern.compile(
            "^ONEDNN_ISA_HOST (\\S+) (DATA_TYPE|TRAINING) ([01])$", Pattern.MULTILINE);
    private static final Pattern OPENVINO_HOST = Pattern.compile("^OPENVINO_ISA_HOST (\\S+) ([01])$", Pattern.MULTILINE);
    private static final Pattern EFFECTIVE = Pattern.compile("^ONEDNN_ISA_EFFECTIVE (\\S+) (\\d+)$", Pattern.MULTILINE);

    /** The named levels, ascending, as the report spells them. */
    private static final List<String> LEVELS = Arrays.asList("sse41", "avx", "avx2", "avx2_vnni", "avx2_vnni_2",
            "avx512_core", "avx512_core_vnni", "avx512_core_bf16", "avx512_core_fp16", "avx512_core_amx",
            "avx512_core_amx_fp16");
    private static final List<String> TYPES = Arrays.asList("FLOAT", "BFLOAT16", "HALF");

    /**
     * Which named levels hold each feature mayiuse asks for, transcribed from oneDNN's ISA hierarchy
     * (cpu_isa_traits.hpp:121-138): avx512_core and everything above it hold avx512_core; avx512_core_fp16 and the
     * AMX levels above it hold avx512_core_fp16; only avx2_vnni_2 holds avx2_vnni_2 (avx512_core does not include
     * the VEX VNNI-2 / NE-CONVERT bits).
     */
    private static boolean holdsAvx512Core(String level) {
        return LEVELS.indexOf(level) >= LEVELS.indexOf("avx512_core");
    }

    private static boolean holdsAvx512CoreFp16(String level) {
        return LEVELS.indexOf(level) >= LEVELS.indexOf("avx512_core_fp16");
    }

    private static boolean holdsAvx2Vnni2(String level) {
        return level.equals("avx2_vnni_2");
    }

    /** oneDNN 3.8.1 src/cpu/platform.cpp:109-170, with TRAINING as data && training. */
    private static boolean oneDnnExpected(String level, String type, String check) {
        final boolean data;
        final boolean training;
        switch (type) {
            case "FLOAT":
                return true;
            case "BFLOAT16":
                data = holdsAvx512Core(level) || holdsAvx2Vnni2(level);
                training = holdsAvx512Core(level);
                break;
            case "HALF":
                data = holdsAvx512CoreFp16(level) || holdsAvx2Vnni2(level);
                training = holdsAvx512CoreFp16(level);
                break;
            default:
                throw new IllegalArgumentException(type);
        }
        return check.equals("TRAINING") ? data && training : data;
    }

    /** OpenVINO 2026.0.0 intel_cpu/src/utils/precision_support.cpp:16-45. */
    private static boolean openVinoExpected(String level, String type) {
        switch (type) {
            case "FLOAT":
                return true;
            case "BFLOAT16":
                return holdsAvx512Core(level) || holdsAvx2Vnni2(level);
            case "HALF":
                return holdsAvx512CoreFp16(level) || holdsAvx2Vnni2(level);
            default:
                throw new IllegalArgumentException(type);
        }
    }

    private String report;

    @BeforeEach
    void setUp() {
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"),
                "this build was not compiled with HAVE_ONEDNN, so neither mirror exists");
        report = TranscendentalUlp.inventoryReport();
    }

    @Test
    void oneDnnMirrorMatchesPlatformCppAtEveryLevel() {
        final Map<String, Boolean> rows = new LinkedHashMap<>();
        final Matcher m = ONEDNN_ROW.matcher(report);
        while (m.find()) rows.put(m.group(1) + "/" + m.group(2) + "/" + m.group(3), m.group(4).equals("1"));
        for (String level : LEVELS) {
            for (String type : TYPES) {
                for (String check : Arrays.asList("DATA_TYPE", "TRAINING")) {
                    final String key = level + "/" + type + "/" + check;
                    final Boolean actual = rows.get(key);
                    assertNotNull(actual, "the inventory report has no ONEDNN_ISA_ADMISSION row for " + key);
                    assertEquals(oneDnnExpected(level, type, check), actual,
                            "oneDnnIsaComputesAt disagrees with oneDNN 3.8.1 platform.cpp at " + key);
                }
            }
        }
        assertEquals(LEVELS.size() * TYPES.size() * 2, rows.size(),
                "the report names a level or type this table does not: " + rows.keySet());
    }

    @Test
    void openVinoMirrorMatchesPrecisionSupportAtEveryLevel() {
        final Map<String, Boolean> rows = new LinkedHashMap<>();
        final Matcher m = OPENVINO_ROW.matcher(report);
        while (m.find()) rows.put(m.group(1) + "/" + m.group(2), m.group(3).equals("1"));
        for (String level : LEVELS) {
            for (String type : TYPES) {
                final String key = level + "/" + type;
                final Boolean actual = rows.get(key);
                assertNotNull(actual, "the inventory report has no OPENVINO_ISA_ADMISSION row for " + key);
                assertEquals(openVinoExpected(level, type), actual,
                        "openVinoCpuIsaComputesAt disagrees with OpenVINO 2026.0 precision_support.cpp at " + key);
            }
        }
        assertEquals(LEVELS.size() * TYPES.size(), rows.size(),
                "the report names a level or type this table does not: " + rows.keySet());
    }

    @Test
    void hostAnswersAreTheTableAtTheEffectiveLevel() {
        final Matcher effective = EFFECTIVE.matcher(report);
        assertTrue(effective.find(), "the inventory report has no ONEDNN_ISA_EFFECTIVE line");
        final String level = effective.group(1);
        assertTrue(LEVELS.contains(level), "this host's effective oneDNN ISA (" + level + ", " + effective.group(2)
                + ") is not a named level, so its admission cannot be checked against the table");

        final Matcher host = ONEDNN_HOST.matcher(report);
        int oneDnnRows = 0;
        while (host.find()) {
            oneDnnRows++;
            assertEquals(oneDnnExpected(level, host.group(1), host.group(2)), host.group(3).equals("1"),
                    "this host's oneDNN " + host.group(1) + "/" + host.group(2) + " admission at " + level
                            + " is not oneDNN's rule");
        }
        assertEquals(TYPES.size() * 2, oneDnnRows, "expected one ONEDNN_ISA_HOST row per type and check");

        final Matcher ovHost = OPENVINO_HOST.matcher(report);
        int ovRows = 0;
        while (ovHost.find()) {
            ovRows++;
            assertEquals(openVinoExpected(level, ovHost.group(1)), ovHost.group(2).equals("1"),
                    "this host's OpenVINO " + ovHost.group(1) + " admission at " + level
                            + " is not OpenVINO's rule");
        }
        assertEquals(TYPES.size(), ovRows, "expected one OPENVINO_ISA_HOST row per type");
    }

    /**
     * The unchanged witness: on a plain AVX2 host (this project's 5950X) neither vendor computes a 16-bit float, so
     * the widened mirrors admit exactly what the former avx512_core_bf16 / amx_fp16 gate admitted there: nothing.
     */
    @Test
    void plainAvx2HostAdmitsNoSixteenBitCompute() {
        final Matcher effective = EFFECTIVE.matcher(report);
        assertTrue(effective.find(), "the inventory report has no ONEDNN_ISA_EFFECTIVE line");
        assumeTrue(effective.group(1).equals("avx2") || effective.group(1).equals("avx2_vnni"),
                "this host is not plain AVX2 (" + effective.group(1) + "); the table check above covers it");
        final Matcher host = ONEDNN_HOST.matcher(report);
        while (host.find()) {
            if (host.group(1).equals("FLOAT")) continue;
            assertFalse(host.group(3).equals("1"), "a plain AVX2 host must admit no oneDNN " + host.group(1) + "/"
                    + host.group(2) + " compute");
        }
        final Matcher ovHost = OPENVINO_HOST.matcher(report);
        while (ovHost.find()) {
            if (ovHost.group(1).equals("FLOAT")) continue;
            assertFalse(ovHost.group(2).equals("1"), "a plain AVX2 host must admit no OpenVINO " + ovHost.group(1)
                    + " compute");
        }
    }
}
