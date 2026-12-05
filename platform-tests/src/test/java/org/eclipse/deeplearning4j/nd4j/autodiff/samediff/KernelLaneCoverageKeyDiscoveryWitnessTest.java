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

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.serde.json.JsonMappers;
import org.nd4j.shade.jackson.databind.JsonNode;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Pure read-only witness for ADR-0202 CWU-1.2 key discovery: verifies that descriptor-driven
 * pre-filtering and process-wide probe memoization in {@code KernelLaneCoverage.cpp}'s
 * {@code coverageKeysOf} / {@code outputTypeArgumentOf} / {@code memoizedOutputDArgKeyed} stay
 * deterministic across engines and repeat sweeps and preserve raw-byte {@code bitcast}
 * cross-domain pairs. Whole-census BEFORE/AFTER key capture lives exclusively in
 * {@code CoverageKeyBaselineTest}.
 */
class KernelLaneCoverageKeyDiscoveryWitnessTest {

    private static final List<String> STORM_AND_CONTROL_ROWS = Collections.unmodifiableList(Arrays.asList(
            "cast",
            "fused_norm_quantize",
            "modelopt_fp8_linear",
            "modelopt_nvfp4_linear",
            "randomuniform",
            "bitcast"));

    private static Set<String> censusKeysForRow(String row) throws Exception {
        String json = Nd4j.getNativeOps().kernelSpecRowCoverageCensusReport(row);
        assertNotNull(json, row + ": kernelSpecRowCoverageCensusReport returned null");
        assertFalse(json.startsWith("{\"coverage\":[],\"error\":"),
                row + ": row census returned an error: " + json);
        JsonNode root = JsonMappers.getMapper().readTree(json);
        JsonNode coverage = root.get("coverage");
        assertNotNull(coverage, row + ": missing coverage array in " + json);
        assertTrue(coverage.isArray() && coverage.size() > 0, row + ": empty coverage array");

        Map<String, Set<String>> keysByEngine = new LinkedHashMap<>();
        for (JsonNode cell : coverage) {
            if (!row.equals(cell.get("row").asText())) continue;
            String engine = cell.get("engine").asText();
            String key = cell.get("key").asText();
            keysByEngine.computeIfAbsent(engine, unused -> new TreeSet<>()).add(key);
        }
        assertFalse(keysByEngine.isEmpty(), row + ": no census cells found for row");
        Set<String> expected = keysByEngine.values().iterator().next();
        for (Map.Entry<String, Set<String>> entry : keysByEngine.entrySet()) {
            assertEquals(expected, entry.getValue(),
                    row + ": engine " + entry.getKey() + " produced a different key set than the first engine");
        }
        return expected;
    }

    @Test
    void stormRowsAreDeterministicAcrossEnginesAndMemoizedRepeatSweeps() throws Exception {
        for (String row : STORM_AND_CONTROL_ROWS) {
            Set<String> first = censusKeysForRow(row);
            assertFalse(first.isEmpty(), row + ": expected non-empty census key set");
            Set<String> second = censusKeysForRow(row);
            assertEquals(first, second, row + ": memoized repeat sweep must return identical keys");
        }
    }

    @Test
    void castKeepsNumericBoolPairsAndExcludesStringNumericCrossPairs() throws Exception {
        Set<String> actual = censusKeysForRow("cast");
        assertTrue(actual.contains("F32>F32"), "cast must keep F32>F32: " + actual);
        assertTrue(actual.contains("F32>I32"), "cast must keep F32>I32: " + actual);
        assertTrue(actual.contains("I8>F64"), "cast must keep I8>F64: " + actual);
        assertTrue(actual.contains("BOOL>I32"), "cast must keep BOOL>I32: " + actual);
        assertFalse(actual.contains("F32>UTF8"), "cast must not admit numeric->string F32>UTF8: " + actual);
        assertFalse(actual.contains("I32>UTF16"), "cast must not admit numeric->string I32>UTF16: " + actual);
        assertFalse(actual.contains("BOOL>UTF32"), "cast must not admit numeric->string BOOL>UTF32: " + actual);
        assertEquals(actual, censusKeysForRow("cast"), "memoized repeat sweep must return identical cast keys");
    }

    @Test
    void bitcastKeepsRawByteCrossDomainPairs() throws Exception {
        Set<String> actual = censusKeysForRow("bitcast");
        assertTrue(actual.contains("F32>I32"), "bitcast must keep equal-width numeric pair F32>I32: " + actual);
        assertTrue(actual.contains("F32>UTF8"), "bitcast must keep equal-width raw-byte pair F32>UTF8: " + actual);
        assertTrue(actual.contains("I32>UTF8"), "bitcast must keep equal-width raw-byte pair I32>UTF8: " + actual);
        assertTrue(actual.contains("F32>F16"), "bitcast must keep narrowing pair F32>F16: " + actual);
        assertTrue(actual.contains("I8>F32"), "bitcast must keep widening pair I8>F32: " + actual);
        assertEquals(actual, censusKeysForRow("bitcast"),
                "memoized repeat sweep must return identical bitcast keys");
    }
}
