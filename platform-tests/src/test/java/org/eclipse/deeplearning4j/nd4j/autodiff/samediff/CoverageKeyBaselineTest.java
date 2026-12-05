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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.serde.json.JsonMappers;
import org.nd4j.shade.jackson.databind.JsonNode;

/**
 * ADR-0202 CWU-1.2 baseline: a capture of every census key the catalog derives, to diff before and after a change to
 * key discovery ({@code KernelLaneCoverage.cpp}'s {@code coverageKeysOf} / {@code outputTypeArgumentOf} /
 * {@code memoizedOutputDArgKeyed} / {@code outputCellBaseRefusal}).
 *
 * <p>The capture holds, sorted:
 * <ul>
 *   <li>{@code CELL <lane> <row> <key>}: every census cell of every registered lane and row
 *       ({@code kernelSpecLaneCoverageCensusReport("", "")}, {@link SharedCatalogReport#CENSUS}), its key only, so a
 *       verdict change is not a key change;
 *   <li>every {@code COVERAGE_EXPECTED <row> <key>} and {@code COVERAGE_BASE_NOT_A_CELL <row> <base> <refusal>} line of
 *       the catalog report's coverage section ({@link SharedCatalogReport#COVERAGE}: rendered by
 *       {@link KernelSpecContract#catalogSectionReport(String)}, the full report's own renderer; the census document
 *       carries no such line).
 * </ul>
 * Both come through {@link SharedCatalogReport}: in a batch that names two or more of its consumer classes, from the
 * one file the batch's writer JVM rendered (one sweep: the census and the coverage section read the same native cell
 * cache); otherwise rendered here, in that order.
 *
 * Lines starting with {@code #} are comments and are never compared.
 *
 * <p>{@code -Dtest.coverageKeys.capture} names the file: a relative name resolves under the batch log directory (the
 * parent of the {@code dl4j.test.results.dir} store run_test_batch.sh hands every test JVM), outside a batch under
 * {@code target/}; an absolute path is used as given. {@code -Dtest.coverageKeys.baseline} names an earlier capture:
 * when given, the test fails on any difference, listing the first {@value #SHOWN_DIFFERENCES} differing lines
 * ({@code -} only in the baseline, {@code +} only in this capture). Without it the test only captures.
 *
 * <p>Select it with {@code -Dtest=CoverageKeyBaselineTest#captureOrCompareCoverageKeys} on {@code nd4j-native}.
 */
class CoverageKeyBaselineTest {

    static final String CAPTURE_PROPERTY = "test.coverageKeys.capture";
    static final String BASELINE_PROPERTY = "test.coverageKeys.baseline";
    private static final String RESULTS_DIR_PROPERTY = "dl4j.test.results.dir";
    private static final String DEFAULT_CAPTURE = "coverage-keys.txt";
    static final int SHOWN_DIFFERENCES = 50;

    @Test
    void captureOrCompareCoverageKeys() throws IOException {
        List<String> lines = new ArrayList<>();
        Set<String> lanes = new TreeSet<>();
        int cells = collectCellKeys(lines, lanes);
        int expected = 0;
        int notACell = 0;
        for (String line : SharedCatalogReport.catalogSectionReport(SharedCatalogReport.COVERAGE).split("\n")) {
            if (line.startsWith("COVERAGE_EXPECTED ")) {
                lines.add(line);
                ++expected;
            } else if (line.startsWith("COVERAGE_BASE_NOT_A_CELL ")) {
                lines.add(line);
                ++notACell;
            }
        }
        assertTrue(cells > 0, "the census has no cell");
        assertTrue(expected > 0, "the coverage section has no COVERAGE_EXPECTED line");
        Collections.sort(lines);

        List<String> file = new ArrayList<>();
        file.add("# CoverageKeyBaselineTest capture (ADR-0202 CWU-1.2)");
        file.add("# lanes=" + String.join(",", lanes) + " cells=" + cells + " expected=" + expected
                + " baseNotACell=" + notACell);
        file.addAll(lines);
        Path capture = capturePath();
        Path parent = capture.toAbsolutePath().getParent();
        if (parent != null) Files.createDirectories(parent);
        Files.write(capture, file, StandardCharsets.UTF_8);
        System.out.println("COVERAGE_KEY_CAPTURE " + capture.toAbsolutePath() + " lines=" + lines.size() + " cells="
                + cells + " expected=" + expected + " baseNotACell=" + notACell);

        String baseline = property(BASELINE_PROPERTY);
        if (!baseline.isEmpty()) compareWithBaseline(Paths.get(baseline), lines, capture);
    }

    /** Appends one {@code CELL <lane> <row> <key>} line per census cell; returns the cell count. */
    private static int collectCellKeys(List<String> lines, Set<String> lanes) throws IOException {
        String json = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.CENSUS);
        assertNotNull(json, "kernelSpecLaneCoverageCensusReport returned no document");
        JsonNode root = JsonMappers.getMapper().readTree(json);
        JsonNode error = root.get("error");
        assertTrue(error == null || error.isNull(), "the census failed: " + (error == null ? "" : error.asText()));
        JsonNode coverage = root.get("coverage");
        assertTrue(coverage != null && coverage.isArray(), "the census has no coverage array");
        int cells = 0;
        for (JsonNode cell : coverage) {
            String lane = cell.get("engine").asText();
            lanes.add(lane);
            lines.add("CELL " + lane + " " + cell.get("row").asText() + " " + cell.get("key").asText());
            ++cells;
        }
        return cells;
    }

    private static void compareWithBaseline(Path baseline, List<String> current, Path capture) throws IOException {
        assertTrue(Files.isRegularFile(baseline), "no baseline capture at " + baseline);
        List<String> previous = new ArrayList<>();
        for (String line : Files.readAllLines(baseline, StandardCharsets.UTF_8))
            if (!line.isEmpty() && !line.startsWith("#")) previous.add(line);
        assertFalse(previous.isEmpty(), "the baseline capture " + baseline + " holds no line");

        // Counted, not set-compared: a line that appears a different number of times is a difference too.
        Map<String, Integer> counts = new TreeMap<>();
        for (String line : previous) counts.merge(line, -1, Integer::sum);
        for (String line : current) counts.merge(line, 1, Integer::sum);
        List<String> differences = new ArrayList<>();
        int onlyBaseline = 0;
        int onlyCurrent = 0;
        for (Map.Entry<String, Integer> entry : counts.entrySet()) {
            int delta = entry.getValue();
            for (int k = 0; k < Math.abs(delta); ++k) differences.add((delta < 0 ? "- " : "+ ") + entry.getKey());
            if (delta < 0) onlyBaseline -= delta;
            if (delta > 0) onlyCurrent += delta;
        }
        if (differences.isEmpty()) {
            System.out.println("COVERAGE_KEY_BASELINE_MATCH " + baseline + " lines=" + current.size());
            return;
        }
        StringBuilder message = new StringBuilder();
        message.append("coverage keys differ from the baseline ").append(baseline).append(" (this capture: ")
                .append(capture.toAbsolutePath()).append("): ").append(onlyBaseline).append(" line(s) only in the ")
                .append("baseline, ").append(onlyCurrent).append(" only in this capture; the first ")
                .append(Math.min(SHOWN_DIFFERENCES, differences.size())).append(':');
        for (int k = 0; k < differences.size() && k < SHOWN_DIFFERENCES; ++k)
            message.append("\n  ").append(differences.get(k));
        fail(message.toString());
    }

    /**
     * {@code -Dtest.coverageKeys.capture} as given when absolute; a relative name (default {@value #DEFAULT_CAPTURE})
     * under the batch log directory, the parent of the {@code dl4j.test.results.dir} store run_test_batch.sh hands
     * every test JVM; outside a batch under {@code target/}.
     */
    static Path capturePath() {
        String named = property(CAPTURE_PROPERTY);
        Path path = Paths.get(named.isEmpty() ? DEFAULT_CAPTURE : named);
        if (path.isAbsolute()) return path;
        String results = property(RESULTS_DIR_PROPERTY);
        if (!results.isEmpty()) {
            Path batchLogDir = Paths.get(results).toAbsolutePath().getParent();
            if (batchLogDir != null) return batchLogDir.resolve(path);
        }
        return Paths.get("target").resolve(path);
    }

    /** The trimmed property, empty when unset or left as an unresolved Maven expression. */
    private static String property(String name) {
        String value = System.getProperty(name, "").trim();
        return value.startsWith("${") ? "" : value;
    }
}
