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
package org.eclipse.deeplearning4j.tests.coverage;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;
import org.nd4j.shade.jackson.databind.node.ObjectNode;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Writes the loaded artifact's op/backend coverage census (ADR-0151): every native op identity,
 * and for every registered lane x identity x dtype the lane's real admission verdict
 * ({@code kernelSpecCatalogReport}, KernelLaneCoverage.cpp), plus the build fingerprint.
 *
 * <p>One JVM loads one artifact, so cross-artifact questions (does Vulkan admit what CUDA
 * admits?) need one census per backend; {@code tools/coverage/collect.sh} runs this test per
 * backend and {@code tools/coverage/op_coverage.py report} merges them. The census is written
 * before any assertion, so a failing artifact still reports what it does cover.
 */
@Tag(TagNames.FULL_CI)
public class OpBackendCoverageCensusTest {

    /** The whole report's first line (formatKernelSpecCatalogReport, KernelSpecConsistency.cpp): the cross-check's issue
     *  count, the same issues.size() kernelSpecCatalogIssueCount() returns for the same check. */
    private static final Pattern CATALOG_ISSUES = Pattern.compile("^KernelSpec catalog cross-check: (\\d+) issue\\(s\\),");

    @Test
    public void writesTheLoadedArtifactCensus() throws IOException {
        NativeOps nativeOps = Nd4j.getNativeOps();
        String artifact = OpCoverageOutput.artifactName(nativeOps);
        Path directory = OpCoverageOutput.censusDirectory();
        Path nativeExport = Files.createTempFile(directory, "native-" + artifact + "-", ".json");
        try {
            String report = nativeOps.kernelSpecCatalogReport(nativeExport.toString());
            // The report's own cross-check count, not a second cross-check: -1 when the check threw (its report is the
            // failure message, no header), as runKernelSpecCatalogCheck returns.
            int catalogIssues = catalogIssueCount(report);
            ObjectMapper mapper = new ObjectMapper();
            JsonNode nativeDocument = mapper.readTree(nativeExport.toFile());

            ObjectNode census = mapper.createObjectNode();
            census.put("schema", OpCoverageOutput.CENSUS_SCHEMA);
            census.put("schemaVersion", OpCoverageOutput.SCHEMA_VERSION);
            census.put("artifact", artifact);
            census.put("nativeOpsClass", nativeOps.getClass().getName());
            census.put("backendClass", Nd4j.getBackend().getClass().getName());
            census.put("buildFingerprint", nativeOps.buildInfoFingerprint());
            census.put("createdAt", Instant.now().toString());
            census.put("catalogIssueCount", catalogIssues);
            census.set("native", nativeDocument);
            census.put("report", report);
            census.put("primitiveDeclarationReport", nativeOps.kernelSpecPrimitiveDeclarationReport());
            census.put("primitiveConformanceReport", nativeOps.kernelSpecPrimitiveConformanceReport());
            Path target = directory.resolve("census-" + artifact + ".json");
            OpCoverageOutput.writeAtomically(target, mapper.writeValueAsBytes(census));
            System.out.println("OP_COVERAGE_CENSUS " + target);

            assertNull(firstCoverageError(report), "native coverage computation failed");
            assertTrue(census.path("primitiveDeclarationReport").asText().contains("PRIMITIVE_DECL "),
                    "native primitive report lists no declarations");
            assertTrue(census.path("primitiveConformanceReport").asText().contains("PRIMITIVE_CELL_TOTALS "),
                    "native primitive conformance report lists no executed cells");
            assertTrue(nativeDocument.path("identities").size() > 0, "census lists no native op identities");
            assertEquals(nativeDocument.path("denominator").asInt(), nativeDocument.path("identities").size(),
                    "census denominator must equal its identity count");
            assertEquals(0, catalogIssues, "KernelSpec catalog cross-check reports issues:\n" + report);
        } finally {
            Files.deleteIfExists(nativeExport);
        }
    }

    private static int catalogIssueCount(String report) {
        Matcher header = CATALOG_ISSUES.matcher(report == null ? "" : report);
        return header.find() ? Integer.parseInt(header.group(1)) : -1;
    }

    private static String firstCoverageError(String report) {
        for (String line : report.split("\n")) {
            if (line.startsWith("COVERAGE_ERROR")) {
                return line;
            }
        }
        return null;
    }
}
