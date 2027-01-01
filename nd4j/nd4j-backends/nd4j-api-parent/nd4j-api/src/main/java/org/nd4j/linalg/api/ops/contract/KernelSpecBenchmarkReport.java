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

import java.util.Collections;
import java.util.List;
import java.util.Locale;

/**
 * Immutable verify-then-benchmark report produced by {@link KernelSpecTester#benchmarkAndVerify}.
 * Pairs full multi-mode numerical verification with baseline vs tuned median execution latency.
 */
public final class KernelSpecBenchmarkReport {

    public static final class BenchmarkEntry {
        private final String opName;
        private final String caseName;
        private final String dtype;
        private final double baselineMedianMs;
        private final double tunedMedianMs;
        private final double speedup;
        private final double maxAbsError;
        private final double maxRelError;

        public BenchmarkEntry(String opName, String caseName, String dtype,
                              double baselineMedianMs, double tunedMedianMs,
                              double maxAbsError, double maxRelError) {
            this.opName = opName;
            this.caseName = caseName;
            this.dtype = dtype;
            this.baselineMedianMs = baselineMedianMs;
            this.tunedMedianMs = tunedMedianMs;
            this.speedup = (Double.isFinite(baselineMedianMs) && Double.isFinite(tunedMedianMs) && tunedMedianMs > 0.0)
                    ? (baselineMedianMs / tunedMedianMs)
                    : Double.NaN;
            this.maxAbsError = maxAbsError;
            this.maxRelError = maxRelError;
        }

        public String getOpName() { return opName; }
        public String getCaseName() { return caseName; }
        public String getDtype() { return dtype; }
        public double getBaselineMedianMs() { return baselineMedianMs; }
        public double getTunedMedianMs() { return tunedMedianMs; }
        public double getSpeedup() { return speedup; }
        public double getMaxAbsError() { return maxAbsError; }
        public double getMaxRelError() { return maxRelError; }
    }

    private final String bundleId;
    private final String backendName;
    private final String sideLoaderSummary;
    private final KernelSpecVerificationReport verificationReport;
    private final List<BenchmarkEntry> entries;

    public KernelSpecBenchmarkReport(String bundleId,
                                     String backendName,
                                     String sideLoaderSummary,
                                     KernelSpecVerificationReport verificationReport,
                                     List<BenchmarkEntry> entries) {
        this.bundleId = bundleId;
        this.backendName = backendName;
        this.sideLoaderSummary = sideLoaderSummary == null ? "" : sideLoaderSummary;
        this.verificationReport = verificationReport;
        this.entries = Collections.unmodifiableList(entries);
    }

    public String getBundleId() { return bundleId; }
    public String getBackendName() { return backendName; }
    public String getSideLoaderSummary() { return sideLoaderSummary; }
    public KernelSpecVerificationReport getVerificationReport() { return verificationReport; }
    public List<BenchmarkEntry> getEntries() { return entries; }

    public boolean isPassed() {
        return verificationReport != null && verificationReport.isPassed();
    }

    public String format() {
        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.ROOT,
                "KernelSpecBenchmarkReport[bundle=%s, backend=%s, passed=%s, benchmarks=%d]%n",
                bundleId, backendName, isPassed(), entries.size()));
        if (!sideLoaderSummary.isEmpty()) {
            sb.append("  state: ").append(sideLoaderSummary.replace('\n', ' ')).append('\n');
        }
        if (verificationReport != null && !verificationReport.isPassed()) {
            sb.append(verificationReport.format());
            return sb.toString();
        }
        for (BenchmarkEntry e : entries) {
            String baseStr = Double.isFinite(e.baselineMedianMs)
                    ? String.format(Locale.ROOT, "%.3f ms", e.baselineMedianMs)
                    : "n/a (new op)";
            String spdStr = Double.isFinite(e.speedup)
                    ? String.format(Locale.ROOT, "%.2fx", e.speedup)
                    : "n/a";
            sb.append(String.format(Locale.ROOT,
                    "  [BENCH] %s/%s (%s) baseline=%s tuned=%.3f ms speedup=%s maxAbs=%.3e maxRel=%.3e%n",
                    e.opName, e.caseName, e.dtype, baseStr, e.tunedMedianMs, spdStr, e.maxAbsError, e.maxRelError));
        }
        return sb.toString();
    }
}
