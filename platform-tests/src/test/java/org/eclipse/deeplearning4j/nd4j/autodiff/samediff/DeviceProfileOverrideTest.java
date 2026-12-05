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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.factory.DeviceProfileOverride;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Validation of the device-profile override (ADR 0189, {@link DeviceProfileOverride}): the checks that need no device
 * of any particular engine, only the native override parser and the catalog report. The override removes capabilities
 * from the device profile every lane sees, so a capable device runs the exact legalizing paths a device that lacks the
 * feature would run; it only ever removes, and a spec that names something unknown, or would add a capability the
 * hardware lacks, is rejected with the native reason while the previous override stays in force.
 *
 * <p>Covered here (the validation half of the unit's test plan):
 * <ul>
 *   <li>an unknown engine, an unknown capability and a malformed item throw {@link IllegalArgumentException} and leave
 *       the previous override exactly as it was;</li>
 *   <li>a scope sets the override and close restores the previous one; nested scopes restore in reverse order; an
 *       empty scope removes the override for its duration;</li>
 *   <li>closing out of order throws and keeps the outer scope open; closing twice does nothing;</li>
 *   <li>the catalog report states the override ({@code DEVICE_PROFILE_OVERRIDE}) and, with and without it, the
 *       device-type self-check reports {@code defects=0}.</li>
 * </ul>
 *
 * <p>The per-engine rows (a restricted profile executes the legalized path and matches native bit for bit) need a
 * device lane and run on a host that has one: {@code -Dnd4j.environment.deviceProfileOverride=vulkan=-FP64,-INT64} on
 * the Vulkan artifact exercises the same override for a whole suite.
 *
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-native -Dtest=DeviceProfileOverrideTest \
 *       2&gt;&amp;1 | tee /tmp/device-profile-override-cpu.log
 * </pre>
 */
@NativeTag
@Tag("dsp")
@Isolated("The device-profile override is one process-wide value")
@Execution(ExecutionMode.SAME_THREAD)
public class DeviceProfileOverrideTest {

    /** A removal of one capability: legal before any backend registered its devices, on any artifact. */
    private static final String REDUCED = "vulkan=-FP64";
    private static final String REDUCED_MORE = "vulkan=-FP64,-INT64";

    /** The device-type legalization section, which carries the override and self-check lines these tests read. */
    private static String report() {
        return Nd4j.getNativeOps().kernelSpecDeviceTypeLegalizationReport();
    }

    @Test
    public void unknownEngineIsRejectedAndTheOverrideStaysUnchanged() {
        final String before = DeviceProfileOverride.current();
        final IllegalArgumentException rejected = assertThrows(IllegalArgumentException.class,
                () -> DeviceProfileOverride.scope("not_an_engine_xyz=-FP64"));
        assertTrue(rejected.getMessage().contains("not_an_engine_xyz"),
                "the rejection must name the unknown engine: " + rejected.getMessage());
        assertEquals(before, DeviceProfileOverride.current(),
                "a rejected spec must leave the previous override in force");
    }

    @Test
    public void unknownCapabilityIsRejectedAndTheOverrideStaysUnchanged() {
        final String before = DeviceProfileOverride.current();
        final IllegalArgumentException rejected = assertThrows(IllegalArgumentException.class,
                () -> DeviceProfileOverride.scope("vulkan=-NOT_A_CAPABILITY_XYZ"));
        assertTrue(rejected.getMessage().contains("NOT_A_CAPABILITY_XYZ"),
                "the rejection must name the unknown capability: " + rejected.getMessage());
        assertEquals(before, DeviceProfileOverride.current(),
                "a rejected spec must leave the previous override in force");
    }

    @Test
    public void malformedItemIsRejectedAndTheOverrideStaysUnchanged() {
        final String before = DeviceProfileOverride.current();
        assertThrows(IllegalArgumentException.class, () -> DeviceProfileOverride.scope("vulkan"));
        assertThrows(IllegalArgumentException.class, () -> DeviceProfileOverride.scope("=-FP64"));
        assertThrows(IllegalArgumentException.class, () -> DeviceProfileOverride.scope("vulkan=,"));
        assertEquals(before, DeviceProfileOverride.current(),
                "a rejected spec must leave the previous override in force");
    }

    @Test
    public void nullSpecIsRejected() {
        assertThrows(IllegalArgumentException.class, () -> DeviceProfileOverride.scope(null));
    }

    @Test
    public void scopeSetsTheOverrideAndCloseRestoresThePreviousOne() {
        final String before = DeviceProfileOverride.current();
        try (DeviceProfileOverride scope = DeviceProfileOverride.scope(REDUCED)) {
            assertEquals(REDUCED, scope.requested());
            assertEquals(before, scope.previous(), "the scope records the override it replaced");
            assertEquals(DeviceProfileOverride.current(), scope.effective());
            assertTrue(scope.effective().contains("FP64"), "the effective override must state the removed capability: "
                    + scope.effective());
            assertNotEquals(before, DeviceProfileOverride.current(), "the scope must change the override in force");
        }
        assertEquals(before, DeviceProfileOverride.current(), "closing the scope must restore the previous override");
    }

    @Test
    public void nestedScopesRestoreInReverseOrder() {
        final String before = DeviceProfileOverride.current();
        try (DeviceProfileOverride outer = DeviceProfileOverride.scope(REDUCED)) {
            final String outerEffective = outer.effective();
            try (DeviceProfileOverride inner = DeviceProfileOverride.scope(REDUCED_MORE)) {
                assertEquals(outerEffective, inner.previous(), "the inner scope replaces the outer one's override");
                assertTrue(inner.effective().contains("INT64"), "the inner scope removes INT64 too: "
                        + inner.effective());
            }
            assertEquals(outerEffective, DeviceProfileOverride.current(),
                    "closing the inner scope must restore the outer scope's override");
        }
        assertEquals(before, DeviceProfileOverride.current(),
                "closing the outer scope must restore the override from before both");
    }

    @Test
    public void emptyScopeRemovesTheOverrideForItsDuration() {
        try (DeviceProfileOverride reduced = DeviceProfileOverride.scope(REDUCED)) {
            final String reducedEffective = reduced.effective();
            try (DeviceProfileOverride unrestricted = DeviceProfileOverride.scope("")) {
                assertEquals("", DeviceProfileOverride.current(),
                        "an empty scope must give the unrestricted device even inside a reduced one");
            }
            assertEquals(reducedEffective, DeviceProfileOverride.current(),
                    "closing the empty scope must bring the reduced override back");
        }
    }

    @Test
    public void closingOutOfOrderThrowsAndKeepsTheOuterScopeOpen() {
        final String before = DeviceProfileOverride.current();
        final DeviceProfileOverride outer = DeviceProfileOverride.scope(REDUCED);
        final DeviceProfileOverride inner = DeviceProfileOverride.scope(REDUCED_MORE);
        try {
            assertThrows(IllegalStateException.class, outer::close,
                    "closing the outer scope while the inner one is open must fail");
            assertTrue(DeviceProfileOverride.current().contains("INT64"),
                    "the failed close must leave the inner scope's override in force");
        } finally {
            inner.close();
            outer.close();
        }
        assertEquals(before, DeviceProfileOverride.current(), "closing in order restores the original override");
    }

    @Test
    public void closingTwiceDoesNothing() {
        final String before = DeviceProfileOverride.current();
        final DeviceProfileOverride scope = DeviceProfileOverride.scope(REDUCED);
        scope.close();
        scope.close();
        assertEquals(before, DeviceProfileOverride.current(), "a second close must not change the override");
    }

    @Test
    public void reportStatesTheOverride() {
        final String without = report();
        assertTrue(without.contains("DEVICE_PROFILE_OVERRIDE"), "the catalog report carries no DEVICE_PROFILE_OVERRIDE "
                + "line: the native library predates the device-profile override");
        try (DeviceProfileOverride scope = DeviceProfileOverride.scope(REDUCED)) {
            final String with = report();
            assertTrue(with.contains("DEVICE_PROFILE_OVERRIDE"), "the report states no override line under a scope");
            assertNotEquals(without, with, "the report must change when the override changes: " + scope);
        }
        assertEquals(without, report(), "the report returns to its unrestricted text when the scope closes");
    }

    @Test
    public void deviceTypeSelfCheckHoldsWithAndWithoutTheOverride() {
        assertSelfCheckClean(report(), "without an override");
        try (DeviceProfileOverride scope = DeviceProfileOverride.scope(REDUCED_MORE)) {
            assertSelfCheckClean(report(), "under " + scope.requested());
        }
    }

    private static void assertSelfCheckClean(String report, String context) {
        final String marker = "DEVICE_TYPE_LEGALIZATION_SELF_CHECK";
        final int at = report.indexOf(marker);
        assertTrue(at >= 0, context + ": the report carries no " + marker + " line");
        final int end = report.indexOf('\n', at);
        final String line = report.substring(at, end < 0 ? report.length() : end);
        assertTrue(line.contains("defects=0"), context + ": the device-type self-check found defects: " + line);
        assertFalse(report.contains("DEVICE_TYPE_LEGALIZATION_DEFECT"),
                context + ": the report lists a device-type legalization defect");
    }
}
