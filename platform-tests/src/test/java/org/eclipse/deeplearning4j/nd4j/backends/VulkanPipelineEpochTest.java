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
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0192 section 4: the in-memory configuration-stamp epoch of {@code VulkanPipelineCache}.
 *
 * <p>Every live, evicted and verified-bundle pipeline carries the emission-oracle stamp
 * ({@code kernelspec::emissionOracleStamp()}) it was last proven current at. A lookup under the same stamp serves the
 * entry without replaying anything. A lookup under a different stamp replays the entry's emission-oracle tape once
 * ({@code oracleTapeCurrent}): a current tape advances the entry's stamp and the entry is served, a stale tape
 * retires it and the op is lowered again under the current settings. Either way the entry the lookup leaves behind is
 * proven at the current stamp, so the NEXT lookup under the same settings must be an in-memory hit.
 *
 * <p>The setting flipped here is the helpers dispatch setting, which the stamp covers. Whether the op's
 * own tape consulted it decides only whether the flip retires (and re-lowers) or keeps the pipeline; both are correct,
 * and the per-phase compile counts are logged so a run shows which happened. What the test asserts holds in both cases:
 * <ol>
 *   <li>no flip ever costs more lowerings than the cold call did (each pipeline is revalidated at most once);</li>
 *   <li>the call after a flip, under unchanged settings, compiles nothing (no revalidation thrash);</li>
 *   <li>back under the original settings, the op's output is bit-identical to the cold call's.</li>
 * </ol>
 * The compile counter counts in-memory pipeline-cache misses whatever the SPIR-V source
 * ({@code VulkanPipelineCache::totalPipelineCompiles}), so the disk tiers cannot hide a miss.
 *
 * <p>Run from platform-tests:
 * <pre>
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-vulkan -Dbackend.artifactId=nd4j-vulkan \
 *     -Dtest=VulkanPipelineEpochTest 2&gt;&amp;1 | tee /tmp/vulkan-pipeline-epoch.log
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@Isolated("Flips a process-wide helpers setting and drops the device-wide in-memory pipeline caches")
@DisplayName("Vulkan pipeline cache: configuration-stamp epoch")
public class VulkanPipelineEpochTest {

    /** segment_softmax lowers on Vulkan eagerly (VulkanPipelineCachePinReentrancyTest#oneOpClassAtTwoExtentsCompilesOnce). */
    private static final String OP = "segment_softmax";
    private static final int ROWS = 4;
    private static final int INNER = 96;

    private static boolean vulkanBackend;
    private static VulkanNativeOps vulkanOps;
    private static int selectedDeviceId = -1;
    private static boolean mlirEnabled;

    @BeforeAll
    static void setup() {
        vulkanBackend = Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
        if (!vulkanBackend) {
            log.warn("VulkanPipelineEpochTest: the active backend is not Vulkan; run with -Ptest-vulkan");
            return;
        }
        vulkanOps = NativeOpsHolder.getInstance().getVulkanNativeOps();
        assertNotNull(vulkanOps, "The Vulkan backend is active but exposes no Vulkan NativeOps");
        VulkanTestDevices.Selection selection = VulkanTestDevices.select(vulkanOps);
        if (selection != null) {
            selectedDeviceId = selection.deviceId();
            selection.activate();
            log.info("Selected {}", selection);
        }
        mlirEnabled = Nd4j.getEnvironment().isMlirEnabled();
    }

    private static void requireVulkanMlir() {
        assumeTrue(vulkanBackend, "Needs the Vulkan backend: run with -Ptest-vulkan");
        assumeTrue(selectedDeviceId >= 0, "getAvailableDevices()==0: no Vulkan device present");
        assumeTrue(mlirEnabled, "The chip build has no MLIR to SPIR-V compiler, so no pipeline is ever lowered");
        assumeTrue(vulkanOps.getVulkanSpirvCompileCount() >= 0, "The binding reports no SPIR-V compile counter");
    }

    private static DynamicCustomOp op() {
        float[] data = new float[ROWS * INNER];
        for (int i = 0; i < data.length; i++) data[i] = (i % 97) * 0.01f;
        INDArray x = Nd4j.createFromArray(data).reshape(ROWS, INNER);
        return DynamicCustomOp.builder(OP)
                .addInputs(x, Nd4j.createFromArray(0L, 0L, 1L, 1L))
                .addIntegerArguments(2).build();
    }

    /** One eager call: the pipeline compiles it cost, and its output. */
    private static final class Call {
        final long compiles;
        final float[] output;

        Call(long compiles, float[] output) {
            this.compiles = compiles;
            this.output = output;
        }
    }

    private static Call run() {
        DynamicCustomOp op = op();
        long before = vulkanOps.getVulkanPipelineCompileCount();
        Nd4j.exec(op);
        long compiles = vulkanOps.getVulkanPipelineCompileCount() - before;
        return new Call(compiles, op.getOutputArgument(0).dup().data().asFloat());
    }

    @Test
    @DisplayName("a settings flip revalidates each cached pipeline at most once, then serves it from memory")
    @Timeout(value = 20, unit = TimeUnit.MINUTES)
    void settingsFlipRevalidatesOnceThenHits() {
        requireVulkanMlir();
        assertEquals(1, vulkanOps.setDevice(selectedDeviceId),
                () -> "setDevice(" + selectedDeviceId + ") failed: " + vulkanOps.lastErrorMessage());
        Environment env = Nd4j.getEnvironment();
        boolean original = env.helpersAllowed();
        // Device-wide in-memory caches: drop them so the cold call is a miss whatever ran earlier in this JVM.
        vulkanOps.invalidateTritonCache();
        try {
            Call cold = run();
            assertTrue(cold.compiles >= 1, "PRECONDITION: " + OP + " compiled no pipeline after the in-memory caches "
                    + "were dropped (it ran natively, or never reached the lowering), so this row shows nothing");
            Call warm = run();
            assertEquals(0L, warm.compiles, OP + ": an unchanged stamp must be an in-memory hit");
            assertArrayEquals(cold.output, warm.output, 0.0f, OP + ": a cached pipeline must reproduce its output");

            env.allowHelpers(!original);
            assertEquals(!original, env.helpersAllowed(),
                    "The Vulkan environment did not apply the helpers setting");
            Call flipped = run();
            assertTrue(flipped.compiles <= cold.compiles, OP + ": a settings flip lowered " + flipped.compiles
                    + " pipelines, more than the cold call's " + cold.compiles
                    + " (each cached pipeline is revalidated at most once)");
            Call flippedWarm = run();
            assertEquals(0L, flippedWarm.compiles, OP + ": after the flip was revalidated the stamp is unchanged, so the "
                    + "next call must be an in-memory hit");

            env.allowHelpers(original);
            Call restored = run();
            assertTrue(restored.compiles <= cold.compiles, OP + ": restoring the setting lowered " + restored.compiles
                    + " pipelines, more than the cold call's " + cold.compiles);
            Call restoredWarm = run();
            assertEquals(0L, restoredWarm.compiles, OP + ": after the restore was revalidated the next call must be an "
                    + "in-memory hit");
            assertArrayEquals(cold.output, restored.output, 0.0f,
                    OP + ": under the original settings the output must be bit-identical to the cold call's");
            assertArrayEquals(cold.output, restoredWarm.output, 0.0f,
                    OP + ": under the original settings the cached output must be bit-identical to the cold call's");
            log.info("{}: compiles cold={} flip={} restore={} ({} means the flip retired a pipeline whose tape read "
                            + "the helpers setting; 0 means every tape replayed current)",
                    OP, cold.compiles, flipped.compiles, restored.compiles, "> 0");
        } finally {
            env.allowHelpers(original);
        }
    }
}
