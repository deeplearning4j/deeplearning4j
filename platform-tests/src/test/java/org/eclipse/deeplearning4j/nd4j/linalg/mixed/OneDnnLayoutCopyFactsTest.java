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

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Measurement of the oneDNN LAYOUT/1 copies (onednnLayoutPrimitives.cpp): the native probe
 * {@code oneDnnLayoutCopyFactsReport()} runs the primitive's own flat, slice, concat and split copies (and the permute
 * rows' native copy) over special values of every storage type, at each operand's own oneDNN element and through the
 * byte carrier, and prints one {@code ONEDNN_LAYOUT_COPY} line per case into the KernelSpec inventory, naming every
 * oneDNN implementation the copy ran with its source and destination descriptors and the first element whose bits
 * changed.
 *
 * <p>A layout copy computes nothing, so anything but the same bits is a defect. The registered rows run the byte
 * carrier, so every {@code carrier=1} line must be {@code exact=1}; the own-type lines ({@code carrier=0}) are
 * oneDNN's facts and are recorded, not asserted. The lines go to the log and to
 * {@code -Donednn.layout.report=<file>} (default: {@code onednn-layout-copy-facts.txt} beside the batch's
 * {@code dl4j.test.results.dir}).
 */
public class OneDnnLayoutCopyFactsTest {

    /** The probe's forms, in the order the native report runs them; {@code permute} has no oneDNN description. */
    private static final String[] FORMS = {"flat", "slice_plain", "slice_strided", "slice_transposed",
            "slice_rank_max", "concat_axis0", "concat_last", "concat_transposed", "split_axis0", "split_axis1",
            "unstack", "split_transposed", "split_rank_max", "permute"};

    /** The probed storage types, by the native type names the report prints. */
    private static final String[] TYPES = {"FLOAT", "HALF", "BFLOAT16", "DOUBLE", "FLOAT8", "FLOAT8_E5M2", "INT8",
            "UINT8", "INT16", "UINT16", "INT32", "UINT32", "INT64", "UINT64", "BOOL"};

    private static final Pattern LINE = Pattern.compile(
            "^ONEDNN_LAYOUT_COPY form=(\\S+) type=(\\S+) carrier=([01]) exact=(0|1|NA) steps=(\\S+) first=(\\S+)$",
            Pattern.MULTILINE);
    private static final Pattern ISA = Pattern.compile("^ONEDNN_ISA_EFFECTIVE .*$", Pattern.MULTILINE);

    @Test
    void layoutCopyFactsAreReportedForEveryFormTypeAndDescription() throws IOException {
        assumeTrue(Nd4j.getEnvironment().isCPU(), "the oneDNN LAYOUT/1 rows are CPU rows");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"), "HAVE_ONEDNN");
        String inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        if (inventory == null || inventory.startsWith("CATALOG_INVENTORY_ERROR")) fail("inventory: " + inventory);

        Map<String, Matcher> lines = new LinkedHashMap<>();
        Matcher line = LINE.matcher(inventory);
        while (line.find()) {
            Matcher copy = LINE.matcher(line.group());
            if (copy.matches()) lines.put(key(copy.group(1), copy.group(2), copy.group(3)), copy);
        }

        List<String> missing = new ArrayList<>();
        for (String form : FORMS) {
            for (String type : TYPES) {
                for (String carrier : "permute".equals(form) ? new String[]{"0"} : new String[]{"0", "1"}) {
                    if (!lines.containsKey(key(form, type, carrier))) missing.add(key(form, type, carrier));
                }
            }
        }

        StringBuilder report = new StringBuilder();
        Matcher isa = ISA.matcher(inventory);
        if (isa.find()) report.append(isa.group()).append('\n');
        int exact = 0, changed = 0, notApplicable = 0;
        StringBuilder changedLines = new StringBuilder();
        for (Matcher copy : lines.values()) {
            report.append(copy.group()).append('\n');
            switch (copy.group(4)) {
                case "1": exact++; break;
                case "NA": notApplicable++; break;
                default:
                    changed++;
                    changedLines.append(copy.group()).append('\n');
            }
        }
        report.append("ONEDNN_LAYOUT_COPY_SUMMARY lines=").append(lines.size()).append(" exact=").append(exact)
                .append(" changed_or_threw=").append(changed).append(" no_native_element=").append(notApplicable)
                .append(" missing=").append(missing.size()).append('\n');
        report.append("--- cases whose bits changed or whose copy threw ---\n").append(changedLines);
        System.out.println(report);
        Path reportPath = reportPath();
        if (reportPath != null) {
            Files.createDirectories(reportPath.toAbsolutePath().getParent());
            Files.write(reportPath, report.toString().getBytes(StandardCharsets.UTF_8));
            System.out.println("oneDNN LAYOUT/1 copy facts written to " + reportPath.toAbsolutePath());
        }

        assertTrue(missing.isEmpty(), "the native probe reported no line for " + missing);
        List<String> carrierChanged = new ArrayList<>();
        for (Matcher copy : lines.values())
            if ("1".equals(copy.group(3)) && !"1".equals(copy.group(4))) carrierChanged.add(copy.group());
        assertTrue(carrierChanged.isEmpty(),
                "the byte carrier the LAYOUT/1 rows run changed bits or threw: " + carrierChanged);
    }

    private static String key(String form, String type, String carrier) {
        return form + " " + type + " carrier=" + carrier;
    }

    private static Path reportPath() {
        String explicit = System.getProperty("onednn.layout.report");
        if (explicit != null && !explicit.isEmpty()) return Path.of(explicit);
        String results = System.getProperty("dl4j.test.results.dir");
        if (results == null || results.isEmpty()) return null;
        Path parent = Path.of(results).toAbsolutePath().getParent();
        return parent == null ? null : parent.resolve("onednn-layout-copy-facts.txt");
    }
}
