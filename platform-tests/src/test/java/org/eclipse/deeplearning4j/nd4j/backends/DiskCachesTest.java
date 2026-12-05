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
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.execution.DspPlanDiskCache;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.factory.DiskCaches;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.FileTime;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Disk-cache size report and purge controls (ADR 0115 / ADR 0093): the DSP
 * plan tier's staleness classification and purge scopes, and the native tiers
 * every artifact reports. Only temp directories are purged.
 */
@Slf4j
@DisplayName("Disk-cache report and purge (DiskCaches)")
public class DiskCachesTest {

    private static final String LIVE = "00000000000000a1";
    private static final String OLD_VERSION = "00000000000000b2";
    private static final String OLD_BUILD = "00000000000000c3";

    private static String fingerprint() {
        // The value DspPlanDiskCache records (it prefers the canonical single-line form).
        String info = NativeOpsHolder.getInstance().getDeviceNativeOps().buildInfoFingerprint();
        return info == null || info.isEmpty() ? "unavailable" : info;
    }

    private static void plan(Path dir, String hash, int version, String fingerprint, String outputs, int binBytes)
            throws Exception {
        Files.write(dir.resolve("dsp_" + hash + ".bin"), new byte[binBytes]);
        Files.writeString(dir.resolve("dsp_" + hash + ".meta"), "dspVersion=" + version + "\noutputSet=" + outputs
                + "\nstructureHash=" + hash + "\nnativeBuildFingerprint=" + fingerprint + "\n");
    }

    private static Map<String, String> reasons(List<DiskCaches.Entry> entries) {
        Map<String, String> byKey = new HashMap<>();
        for (DiskCaches.Entry e : entries) byKey.put(e.getKey(), e.getStaleReason());
        return byKey;
    }

    @Test
    @DisplayName("DSP plan tier: stale classification, report totals and purge scopes")
    void testDspPlanTierReportAndPurge() throws Exception {
        Nd4j.create(1);  // load the backend so the native build fingerprint is readable
        Path dir = Files.createTempDirectory("dsp-plan-report-test");
        String prev = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_DIR);
        System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_DIR, dir.toString());
        try {
            String fp = fingerprint();
            plan(dir, LIVE, 7, fp, "[logits]", 100);
            plan(dir, OLD_VERSION, 6, fp, "[logits]", 200);
            plan(dir, OLD_BUILD, 7, "another-build", "[embeddings]", 300);
            Files.write(dir.resolve("dsp_" + LIVE + ".bin.tmp.1.2"), new byte[10]);  // a live writer's temp
            Path oldTemp = dir.resolve("dsp_" + OLD_BUILD + ".bin.tmp.3.4");
            Files.write(oldTemp, new byte[20]);
            Files.setLastModifiedTime(oldTemp, FileTime.fromMillis(System.currentTimeMillis() - 2L * 3600_000L));
            Files.writeString(dir.resolve("dsp_model_00000000000000d4.idx"), LIVE + "\n");
            Files.writeString(dir.resolve("dsp_model_00000000000000e5.idx"), OLD_BUILD + "\n");
            Path foreign = dir.resolve("notes.txt");
            Files.writeString(foreign, "not a cache entry");

            Map<String, String> reasons = reasons(DspPlanDiskCache.inventory());
            assertEquals("", reasons.get(LIVE), "current version and build: live");
            assertEquals("dsp-version", reasons.get(OLD_VERSION));
            assertEquals("native-build", reasons.get(OLD_BUILD));
            assertEquals("temp", reasons.get("dsp_" + OLD_BUILD + ".bin.tmp.3.4"));
            assertFalse(reasons.containsKey("dsp_" + LIVE + ".bin.tmp.1.2"), "a young temp file belongs to a writer");
            assertEquals("", reasons.get("dsp_model_00000000000000d4.idx"), "an index naming a live plan is live");
            assertEquals("dangling-index", reasons.get("dsp_model_00000000000000e5.idx"));
            assertFalse(reasons.containsKey("notes.txt"), "foreign files are not entries");

            DiskCaches.Tier tier = DiskCaches.report(5).get(0);
            assertEquals(DspPlanDiskCache.TIER, tier.getName());
            assertEquals(List.of(dir.toString()), tier.getDirectories());
            assertTrue(tier.getStaleByReason().containsKey("native-build"), tier.getStaleByReason().toString());

            long staleBytes = tier.getStaleBytes();
            assertEquals(staleBytes, DiskCaches.purge(DspPlanDiskCache.TIER, DiskCaches.SCOPE_STALE, null),
                    "stale purge removes exactly the reported stale bytes");
            assertTrue(Files.exists(dir.resolve("dsp_" + LIVE + ".bin")), "live plans survive a stale purge");
            assertFalse(Files.exists(dir.resolve("dsp_" + OLD_BUILD + ".meta")));

            assertTrue(DiskCaches.purge(DspPlanDiskCache.TIER, DiskCaches.SCOPE_OP, "[logits]") > 0);
            assertFalse(Files.exists(dir.resolve("dsp_" + LIVE + ".bin")), "op scope removes that model's plans");
            assertTrue(Files.exists(foreign), "files the cache does not write are never purged");
        } finally {
            if (prev == null) {
                System.clearProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_DIR);
            } else {
                System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_DIR, prev);
            }
        }
    }

    @Test
    @DisplayName("Every artifact reports the native tiers; bad purge arguments are rejected")
    void testNativeTiersReportedAndArgumentsValidated() {
        Nd4j.create(1);
        List<DiskCaches.Tier> tiers = DiskCaches.report(3);
        List<String> names = tiers.stream().map(DiskCaches.Tier::getName).collect(Collectors.toList());
        // openvino_model / openvino_retired_cache are reported by every artifact (KernelArtifactLayouts), like
        // triton_kernel, so a runtime without the lane can still report and purge them.
        for (String required : new String[]{"dsp_plan", "triton_kernel", "triton_diagnostics", "dsp_replay",
                "openvino_model", "openvino_retired_cache"}) {
            assertTrue(names.contains(required), "report must include tier " + required + ": " + names);
        }
        for (DiskCaches.Tier t : tiers) {
            assertTrue(t.getStaleBytes() <= t.getBytes(), "stale bytes within total for " + t.getName());
            assertTrue(t.getTopOps().size() <= 3, "topOps bound honoured for " + t.getName());
        }
        log.info("Disk-cache report:\n{}", DiskCaches.formatReport(5));

        assertThrows(IllegalArgumentException.class, () -> DiskCaches.purge("all", "everything", null));
        assertThrows(IllegalArgumentException.class, () -> DiskCaches.purge("all", DiskCaches.SCOPE_OP, ""));
        assertThrows(IllegalArgumentException.class,
                () -> DiskCaches.purge("no_such_tier", DiskCaches.SCOPE_STALE, null));
    }
}
