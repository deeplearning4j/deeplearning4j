/*
 * *****************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 * ****************************************************************************
 */

package org.eclipse.deeplearning4j.tests.extensions;

import org.junit.jupiter.api.extension.*;
import org.nd4j.common.tests.results.TestResultStore;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jInitialization;
import org.nd4j.nativeblas.NativeOps;

import java.util.*;

/**
 * Auto-registered JUnit 5 extension that passively records every test result
 * to persistent storage at {@code ~/.dl4j/test-results/}.
 * <p>
 * This extension is registered via
 * {@code META-INF/services/org.junit.jupiter.api.extension.Extension}
 * and requires no annotations or base class changes on test classes.
 * <p>
 * For each test method it records:
 * <ul>
 *   <li>Pass/fail/skip/abort status with duration</li>
 *   <li>JUnit tags</li>
 *   <li>Error message on failure</li>
 *   <li>DSP metrics when DSP diagnostics are active</li>
 * </ul>
 * <p>
 * Disable with {@code -Ddl4j.test.results.disabled=true}.
 */
public class TestResultRecorderExtension implements
        BeforeTestExecutionCallback,
        TestWatcher {

    private static final ExtensionContext.Namespace NS =
            ExtensionContext.Namespace.create(TestResultRecorderExtension.class);
    private static final String START_KEY = "startNanos";

    // ─── Timing capture ─────────────────────────────────────────

    @Override
    public void beforeTestExecution(ExtensionContext context) {
        context.getStore(NS).put(START_KEY, System.nanoTime());
    }

    // ─── Result recording ───────────────────────────────────────

    @Override
    public void testSuccessful(ExtensionContext context) {
        recordResult(context, "PASS", null);
    }

    @Override
    public void testFailed(ExtensionContext context, Throwable cause) {
        recordResult(context, "FAIL", cause);
    }

    @Override
    public void testAborted(ExtensionContext context, Throwable cause) {
        recordResult(context, "ABORT", cause);
    }

    @Override
    public void testDisabled(ExtensionContext context, Optional<String> reason) {
        // For disabled tests, beforeTestExecution never fires — duration is 0
        String testClass = context.getTestClass().map(Class::getName).orElse("unknown");
        String testMethod = context.getTestMethod().map(m -> m.getName()).orElse(null);
        String displayName = context.getDisplayName();
        Set<String> tags = context.getTags();
        String errorMsg = reason.orElse(null);

        TestResultStore.appendResult(testClass, testMethod, displayName,
                "SKIP", 0, tags, errorMsg, null);
    }

    // ─── Internal ───────────────────────────────────────────────

    private void recordResult(ExtensionContext context, String status, Throwable error) {
        try {
            long startNs = context.getStore(NS)
                    .getOrDefault(START_KEY, Long.class, System.nanoTime());
            long durationMs = (System.nanoTime() - startNs) / 1_000_000;

            String testClass = context.getRequiredTestClass().getName();
            String testMethod = context.getRequiredTestMethod().getName();
            String displayName = context.getDisplayName();
            Set<String> tags = context.getTags();
            String errorMsg = error != null ? error.getMessage() : null;

            // Capture DSP metrics if diagnostics are active
            Map<String, Object> dspMetrics = captureDspMetrics();

            TestResultStore.appendResult(testClass, testMethod, displayName,
                    status, durationMs, tags, errorMsg, dspMetrics);
        } catch (Exception e) {
            // Never let recording break tests
        }
    }

    /**
     * Captures DSP diagnostic metrics from the native diagnostics singleton through the
     * public {@link NativeOps} diagnostics API. Returns null if DSP was not active.
     * Only reads when the test already bootstrapped ND4J: this extension runs after every
     * test, so it must never be the first ND4J touch in a fork (that would initialise the
     * backend ahead of tests that configure it before first use).
     */
    private Map<String, Object> captureDspMetrics() {
        if (!Nd4jInitialization.isReady()) {
            return null;
        }
        try {
            NativeOps nativeOps = Nd4j.getNativeOps();

            // Get step count — if 0, DSP wasn't active for this test
            int stepCount = nativeOps.dspDiagGetStepCount();
            if (stepCount == 0) {
                return null;
            }

            Map<String, Object> metrics = new LinkedHashMap<>();
            metrics.put("steps", stepCount);
            metrics.put("events", nativeOps.dspDiagGetTotalEventCount());

            String planReport = nativeOps.dspDiagGetPlanReport();
            if (planReport != null && !planReport.trim().isEmpty()) {
                // Record presence rather than storing the whole report
                metrics.put("hasReport", true);
            }

            return metrics;
        } catch (RuntimeException | LinkageError e) {
            // Backend/native diagnostics unavailable in this JVM — never break the test
            return null;
        }
    }
}
