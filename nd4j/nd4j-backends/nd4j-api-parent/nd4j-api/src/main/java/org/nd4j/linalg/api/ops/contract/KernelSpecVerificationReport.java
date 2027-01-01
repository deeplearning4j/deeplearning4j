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

package org.nd4j.linalg.api.ops.contract;

import lombok.Getter;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Structured verification report produced by {@link KernelSpecTester}.
 *
 * <p>Records every individual check outcome (eager oracle parity, SameDiff DSP parity, F-order and
 * strided-view layout parity, and override-restore checks) plus live lowering-lane admission
 * summaries queried from the active backend.
 */
@Getter
public final class KernelSpecVerificationReport {

    /** Execution mode checked for one test case. */
    public enum CheckMode {
        EAGER,
        SAMEDIFF_DSP,
        LOWERING_LANE,
        LAYOUT_F_ORDER,
        LAYOUT_STRIDED_VIEW,
        OVERRIDE_RESTORE
    }

    /** Outcome of a single verification check. */
    @Getter
    public static final class CaseResult {
        private final String opName;
        private final String caseName;
        private final String dtype;
        private final CheckMode mode;
        private final boolean passed;
        private final double maxAbsDiff;
        private final double maxRelDiff;
        private final String message;

        public CaseResult(String opName, String caseName, String dtype, CheckMode mode,
                          boolean passed, double maxAbsDiff, double maxRelDiff, String message) {
            this.opName = opName;
            this.caseName = caseName;
            this.dtype = dtype;
            this.mode = mode;
            this.passed = passed;
            this.maxAbsDiff = maxAbsDiff;
            this.maxRelDiff = maxRelDiff;
            this.message = message == null ? "" : message;
        }

        @Override
        public String toString() {
            String status = passed ? "PASS" : "FAIL";
            return String.format("[%s] %s/%s (%s, %s) maxAbs=%.3e maxRel=%.3e%s",
                    status, opName, caseName, dtype, mode, maxAbsDiff, maxRelDiff,
                    message.isEmpty() ? "" : " -- " + message);
        }
    }

    private final String bundleId;
    private final List<CaseResult> results;
    private final Map<String, Map<String, String>> laneAdmissions;

    public KernelSpecVerificationReport(String bundleId,
                                        List<CaseResult> results,
                                        Map<String, Map<String, String>> laneAdmissions) {
        this.bundleId = bundleId == null ? "" : bundleId;
        this.results = Collections.unmodifiableList(new ArrayList<>(results));
        Map<String, Map<String, String>> copy = new LinkedHashMap<>();
        if (laneAdmissions != null) {
            for (Map.Entry<String, Map<String, String>> e : laneAdmissions.entrySet()) {
                copy.put(e.getKey(), Collections.unmodifiableMap(new LinkedHashMap<>(e.getValue())));
            }
        }
        this.laneAdmissions = Collections.unmodifiableMap(copy);
    }

    public int totalChecks() {
        return results.size();
    }

    public int passedCount() {
        int count = 0;
        for (CaseResult r : results) {
            if (r.isPassed()) {
                count++;
            }
        }
        return count;
    }

    public int failureCount() {
        return totalChecks() - passedCount();
    }

    public boolean isPassed() {
        return failureCount() == 0;
    }

    public List<CaseResult> failures() {
        List<CaseResult> out = new ArrayList<>();
        for (CaseResult r : results) {
            if (!r.isPassed()) {
                out.add(r);
            }
        }
        return Collections.unmodifiableList(out);
    }

    public void throwIfFailed() {
        if (!isPassed()) {
            throw new IllegalStateException(format());
        }
    }

    public String format() {
        StringBuilder sb = new StringBuilder();
        sb.append("KernelSpecVerificationReport[bundle=").append(bundleId)
                .append(", passed=").append(passedCount())
                .append("/").append(totalChecks())
                .append(", failed=").append(failureCount())
                .append("]\n");
        if (!laneAdmissions.isEmpty()) {
            sb.append("Lane admissions:\n");
            for (Map.Entry<String, Map<String, String>> e : laneAdmissions.entrySet()) {
                sb.append("  ").append(e.getKey()).append(": ").append(e.getValue()).append('\n');
            }
        }
        for (CaseResult r : results) {
            if (!r.isPassed()) {
                sb.append("  ").append(r).append('\n');
            }
        }
        return sb.toString();
    }

    @Override
    public String toString() {
        return format();
    }
}
