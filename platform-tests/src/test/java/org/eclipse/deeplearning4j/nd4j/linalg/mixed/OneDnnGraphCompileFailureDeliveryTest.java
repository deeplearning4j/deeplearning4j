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
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.TranscendentalUlp;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

/**
 * A oneDNN Graph compile that throws must deliver its ORIGINAL error to every later compile of the same partition key,
 * and leave the compiled-partition cache usable for other keys (ADR-0197, libnd4j/cmake/patch_onednn.cmake).
 *
 * <p>oneDNN 3.8.1's {@code cache_t::get_or_create} ({@code src/common/cache_utils.hpp:73-111}, unchanged on upstream
 * main) publishes the creator's promise before {@code create()} runs. A {@code create()} that throws destroyed that
 * promise unfulfilled, so the next compile of the key read {@code std::future_error} "Broken promise" from the
 * poisoned entry, never the library's own error. The inventory report's probe
 * ({@code OneDnnGraphKernelExprLane.cpp oneDnnGraphCompileFailureDelivery}) compiles a Select whose boolean condition
 * has fewer dims than its output -- 3.8.1 throws on it (binary_select takes the condition as src2, whose rank must be
 * the destination's) -- twice under one key, then a valid Select under another key.
 */
class OneDnnGraphCompileFailureDeliveryTest {

    private static final Pattern PROBE =
            Pattern.compile("^ONEDNN_GRAPH_COMPILE_FAILURE_PROBE (\\d+) ([01])$", Pattern.MULTILINE);
    private static final Pattern RESULT =
            Pattern.compile("^ONEDNN_GRAPH_COMPILE_FAILURE (FIRST|SAME_KEY|OTHER_KEY) (.+)$", Pattern.MULTILINE);

    @Test
    void sameKeyRecompileDeliversTheOriginalErrorAndOtherKeysStillCompile() {
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"),
                "this build was not compiled with HAVE_ONEDNN, so there is no oneDNN Graph cache");
        final String report = TranscendentalUlp.inventoryReport();
        final Matcher probe = PROBE.matcher(report);
        assertTrue(probe.find(), "the inventory report has no ONEDNN_GRAPH_COMPILE_FAILURE_PROBE line");
        assertEquals("1", probe.group(1), "the failing probe graph must form exactly one partition");
        assertEquals("1", probe.group(2),
                "the failing probe partition must be supported, or its compile never reaches the partition cache");

        final Map<String, String> results = new LinkedHashMap<>();
        final Matcher m = RESULT.matcher(report);
        while (m.find()) results.put(m.group(1), m.group(2));
        final String first = results.get("FIRST");
        final String sameKey = results.get("SAME_KEY");
        final String otherKey = results.get("OTHER_KEY");
        assertNotNull(first, "the inventory report has no ONEDNN_GRAPH_COMPILE_FAILURE FIRST line");
        assertNotNull(sameKey, "the inventory report has no ONEDNN_GRAPH_COMPILE_FAILURE SAME_KEY line");
        assertNotNull(otherKey, "the inventory report has no ONEDNN_GRAPH_COMPILE_FAILURE OTHER_KEY line");

        assertNotEquals("OK", first, "the probe partition compiled: this oneDNN no longer throws on a rank-short "
                + "Select condition, so the witness proves nothing; give the probe a partition this library throws on");
        assertFalse(first.toLowerCase(Locale.ROOT).contains("broken promise"),
                "the first compile of a fresh key must throw the library's own error, got: " + first);
        assertEquals(first, sameKey, "a recompile of the failed key must deliver the original error, never a "
                + "broken promise from a poisoned cache entry");
        assertEquals("OK", otherKey, "a valid partition under another key must still compile after the failure");
    }
}
