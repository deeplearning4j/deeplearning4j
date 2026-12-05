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

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.LiteralIntRow;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.SampleArgs;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The dtype short codes the kernel catalog report names an operand's type with
 * (KernelLaneCoverage.cpp's {@code nativeCoverageDtypes()}), read back through
 * {@link KernelCatalogConstruction#dtypeFromCode}. The FP8 storage types {@code F8} (E4M3) and
 * {@code F8_E5M2} have codes, so a literal-integer or sampled operand of an FP8 type is exported as
 * itself and parsed as itself, where it once degraded to INT32 on export and to null on parse.
 */
public class KernelCatalogDtypeCodeTest {

    /** The string storage types' codes; no numeric operand carries one. */
    private static final Set<String> STRING_CODES = new HashSet<>(Arrays.asList("UTF8", "UTF16", "UTF32"));

    private static final Pattern LITERAL_INT_CODE = Pattern.compile(
            "^COVERAGE_BUILD_LITERAL_INT \\S+ \\d+ \\d+ (\\S+) ", Pattern.MULTILINE);
    private static final Pattern SAMPLE_DTYPE_CODES = Pattern.compile(
            "^COVERAGE_BUILD_SAMPLE_DTYPE \\S+ (\\S+) \\d+ (\\S+)$", Pattern.MULTILINE);
    /** The dtype mask of a native identity line: a comma-joined list of codes, or "-" for none. */
    private static final Pattern NATIVE_MASK = Pattern.compile(
            "^COVERAGE_NATIVE \\S+ (?:LEGACY|DECLARABLE|LOGIC) \\S+ \\S+ \\S+ (\\S+) \\S+$", Pattern.MULTILINE);

    @Test
    public void fp8CodesNameTheFp8StorageTypes() {
        assertEquals(DataType.FLOAT8, KernelCatalogConstruction.dtypeFromCode("F8"));
        assertEquals(DataType.FLOAT8_E5M2, KernelCatalogConstruction.dtypeFromCode("F8_E5M2"));
    }

    /** Widening the vocabulary keeps every code it already named. */
    @Test
    public void everyCodeOfTheKernelDTypeMaskKeepsItsType() {
        Object[][] expected = {
                {"F32", DataType.FLOAT}, {"F16", DataType.HALF}, {"BF16", DataType.BFLOAT16}, {"F64", DataType.DOUBLE},
                {"I8", DataType.INT8}, {"I16", DataType.INT16}, {"I32", DataType.INT32}, {"I64", DataType.INT64},
                {"U8", DataType.UINT8}, {"U16", DataType.UINT16}, {"U32", DataType.UINT32}, {"U64", DataType.UINT64},
                {"BOOL", DataType.BOOL}};
        for (Object[] entry : expected)
            assertEquals(entry[1], KernelCatalogConstruction.dtypeFromCode((String) entry[0]), (String) entry[0]);
    }

    /** A code is the exact short name: a type's own name, another case, or no name at all is not one. */
    @Test
    public void aNameThatIsNotACodeIsNull() {
        for (String name : new String[]{"FLOAT8", "FLOAT8_E5M2", "f8", "F8_E4M3", "NONE", ""})
            assertNull(KernelCatalogConstruction.dtypeFromCode(name), "'" + name + "'");
    }

    /** A literal-integer operand pinned to an FP8 type keeps it through the report line the exporter writes. */
    @Test
    public void aLiteralIntegerOperandKeepsAnFp8Type() {
        String report = "COVERAGE_BUILD_LITERAL_INT sample_row 0 1 F8 1 3 3 1 2 3\n"
                + "COVERAGE_BUILD_LITERAL_INT sample_row 1 2 F8_E5M2 2 1 2 2 -1 1\n"
                + "COVERAGE_BUILD_LITERAL_INT sample_row 2 3 I32 1 2 2 4 5\n";
        List<LiteralIntRow> rows = KernelCatalogConstruction.parseBuildLiteralInts(report).get("sample_row");
        assertNotNull(rows);
        assertEquals(3, rows.size());
        assertEquals(DataType.FLOAT8, rows.get(0).dtype);
        assertEquals(1, rows.get(0).operandIndex);
        assertArrayEquals(new long[]{3}, rows.get(0).shape);
        assertArrayEquals(new long[]{1, 2, 3}, rows.get(0).values);
        assertEquals(DataType.FLOAT8_E5M2, rows.get(1).dtype);
        assertEquals(2, rows.get(1).operandIndex);
        assertArrayEquals(new long[]{1, 2}, rows.get(1).shape);
        assertArrayEquals(new long[]{-1, 1}, rows.get(1).values);
        assertEquals(DataType.INT32, rows.get(2).dtype);
    }

    /** An operand the probe types as FP8 while another dtype is swept keeps that type through its report line. */
    @Test
    public void aSampledOperandKeepsAnFp8Type() {
        String report = "COVERAGE_BUILD_SAMPLE_DTYPE sample_row F32 1 F8\n"
                + "COVERAGE_BUILD_SAMPLE_DTYPE sample_row F16 1 F8_E5M2\n"
                + "COVERAGE_BUILD_SAMPLE_DTYPE sample_row F32 2 I64\n";
        SampleArgs sample = KernelCatalogConstruction.parseSampleArgs(report).get("sample_row");
        assertNotNull(sample);
        assertEquals(DataType.FLOAT8, sample.statedOperandType(DataType.FLOAT, 1));
        assertEquals(DataType.FLOAT8_E5M2, sample.statedOperandType(DataType.HALF, 1));
        assertEquals(DataType.INT64, sample.statedOperandType(DataType.FLOAT, 2));
        assertNull(sample.statedOperandType(DataType.FLOAT, 0));
    }

    /**
     * A registered row the build-line reads name. kernelSpecRowSweepReport appends the whole
     * formatKernelBuildCoverageReport() -- the COVERAGE_BUILD* lines of every row, not only the named one
     * (NativeOps_dsp_shared.cpp's kernelSpecRowSweepReport) -- so one cheap row carries the full build-line universe
     * without the coverage section's lane sweep.
     */
    private static final String BUILD_LINES_ROW = "gather";

    /**
     * Every code the build lines of the native report name resolves through the parser: the operand types of the
     * literal and sampled operands of every row.
     */
    @Test
    public void everyCodeTheBuildLinesNameIsRead() {
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(BUILD_LINES_ROW);
        assertNotNull(report, "kernelSpecRowSweepReport returned no report");
        assertFalse(report.startsWith("ROW_SWEEP_ERROR"), "kernelSpecRowSweepReport failed: " + report.trim());

        int literalOperands = 0;
        Matcher literal = LITERAL_INT_CODE.matcher(report);
        while (literal.find()) {
            ++literalOperands;
            assertNotNull(KernelCatalogConstruction.dtypeFromCode(literal.group(1)),
                    "COVERAGE_BUILD_LITERAL_INT dtype code: " + literal.group());
        }
        assertTrue(literalOperands > 0, "the build lines have no COVERAGE_BUILD_LITERAL_INT lines");

        Matcher sampled = SAMPLE_DTYPE_CODES.matcher(report);
        while (sampled.find()) {
            assertNotNull(KernelCatalogConstruction.dtypeFromCode(sampled.group(1)),
                    "COVERAGE_BUILD_SAMPLE_DTYPE swept dtype code: " + sampled.group());
            assertNotNull(KernelCatalogConstruction.dtypeFromCode(sampled.group(2)),
                    "COVERAGE_BUILD_SAMPLE_DTYPE operand dtype code: " + sampled.group());
        }
    }

    /**
     * Every code the dtype mask of a native identity names resolves through the parser. The mask's vocabulary is the
     * kernel dtype mask's, the FP8 codes included (KDT_F8, KDT_F8_E5M2). A descriptor that admits any type names both
     * FP8 codes in its mask, so some identity must carry each. The catalog inventory renders the COVERAGE_NATIVE line
     * of EVERY native identity (formatNativeIdentityMaskLines, the coverage section's own renderer, with no lane
     * sweep; ScopedCoverageReportWitnessTest holds the two byte-equal), where kernelSpecRowSweepReport renders only the
     * identities whose KernelSpec row it names. So this read takes the inventory, not the coverage section.
     */
    @Test
    public void everyCodeANativeIdentityMaskNamesIsRead() {
        String report = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        assertNotNull(report, "kernelSpecCatalogInventoryReport returned no report");
        assertFalse(report.startsWith("CATALOG_INVENTORY_ERROR"),
                "kernelSpecCatalogInventoryReport failed: " + report.trim());

        int identities = 0;
        boolean e4m3InAMask = false;
        boolean e5m2InAMask = false;
        Matcher mask = NATIVE_MASK.matcher(report);
        while (mask.find()) {
            ++identities;
            if ("-".equals(mask.group(1))) continue;
            for (String code : mask.group(1).split(",")) {
                if (STRING_CODES.contains(code)) continue;
                assertNotNull(KernelCatalogConstruction.dtypeFromCode(code),
                        "COVERAGE_NATIVE dtype mask code '" + code + "': " + mask.group());
                e4m3InAMask |= "F8".equals(code);
                e5m2InAMask |= "F8_E5M2".equals(code);
            }
        }
        assertTrue(identities > 0, "the catalog inventory has no COVERAGE_NATIVE lines");
        assertTrue(e4m3InAMask, "no native identity names F8 in its dtype mask");
        assertTrue(e5m2InAMask, "no native identity names F8_E5M2 in its dtype mask");
    }
}
