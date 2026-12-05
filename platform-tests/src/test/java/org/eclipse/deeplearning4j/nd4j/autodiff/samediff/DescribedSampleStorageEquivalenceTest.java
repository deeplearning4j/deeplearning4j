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

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * A row's described sample on borrowed storage describes exactly as on fresh storage (rulings 59079c77, a62b718e).
 *
 * <p>{@code describeRowSample} (RowDispatchDescribe.cpp) builds the sample it describes on pooled input buffers and
 * never materializes its outputs ({@code DescribedSampleStorage}). With the VERIFY diagnostic category enabled it
 * also describes the same (row, dtype) on fresh storage and compares the two descriptors field by field, emitting one
 * {@code SAMPLE_DESCRIBE_EQUIVALENCE ... verdict=MATCH|DIVERGE} event per description. The row sweep
 * ({@code kernelSpecRowSweepReport}) describes the named row at every dtype it declares.
 *
 * <p>Each case is one KernelSpec row chosen for a property the borrowed storage must preserve. Run one case with
 * {@code -Dtest.cases.match=<row>}. RED: any DIVERGE, or no MATCH for the named row.
 */
@Slf4j
@Tag("dsp")
@DisplayName("KernelSpec: a described sample on pooled storage describes exactly as on fresh storage")
public class DescribedSampleStorageEquivalenceTest {

    private static final Pattern MESSAGE = Pattern.compile("\"message\": \"((?:[^\"\\\\]|\\\\.)*)\"");
    private static final Pattern EQUIVALENCE =
            Pattern.compile("SAMPLE_DESCRIBE_EQUIVALENCE row=(\\S+) dtype=(\\S+) form=(\\S+) verdict=(MATCH|DIVERGE)\\s?(.*)");

    static Stream<Arguments> rows() {
        return Stream.of(
                Arguments.of("add", "binary elementwise: runtime operands only"),
                Arguments.of("matmul", "contraction: shape fn reads input NDArrays for rank and transposes"),
                Arguments.of("reduce_sum", "value-dependent shape: the axes operand's values size the output"),
                Arguments.of("reshape", "value-dependent shape: a shape operand's values"),
                Arguments.of("range", "value-dependent extent: start/limit/delta values"),
                Arguments.of("concat", "variadic inputs: one borrowed buffer per position"),
                Arguments.of("gather", "INDIRECT index movement: declared index values"),
                Arguments.of("clipbyvalue", "tArgBoundsAscending: scalar bound operands written per sample"),
                Arguments.of("fp8_dequantize", "literalIntInput: a literal operand written per sample"),
                Arguments.of("legacy_shuffle", "tadSlotMoves: sameInputViews and a literal operand"));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("rows")
    public void describedSampleMatchesFreshSample(String row, String covers) {
        String sweep;
        String report;
        try (DspDiagnostics.Scope ignored = DspDiagnostics.scope(DspDiagnostics.VERIFY)) {
            DspDiagnostics.clear();
            sweep = Nd4j.getNativeOps().kernelSpecRowSweepReport(row);
            report = DspDiagnostics.getJsonReport();
        }
        if (sweep == null || sweep.startsWith("ROW_SWEEP_ERROR")) {
            fail("row " + row + " (" + covers + "): the row sweep failed: " + sweep);
        }

        int matches = 0;
        int otherRowEvents = 0;
        List<String> divergences = new ArrayList<>();
        List<String> dtypes = new ArrayList<>();
        Matcher message = MESSAGE.matcher(report == null ? "" : report);
        while (message.find()) {
            Matcher m = EQUIVALENCE.matcher(message.group(1));
            if (!m.find()) continue;
            // A row whose RowGraph or alternatives describe other rows checks those descriptions too.
            if ("DIVERGE".equals(m.group(4))) {
                divergences.add(m.group(1) + "@" + m.group(2) + "/" + m.group(3) + ": " + m.group(5));
            } else if (row.equals(m.group(1))) {
                matches++;
                String cell = m.group(2) + "/" + m.group(3);
                if (!dtypes.contains(cell)) dtypes.add(cell);
            } else {
                otherRowEvents++;
            }
        }
        log.info("row {} ({}): {} MATCH over dtypes {}, {} other-row checks, {} DIVERGE", row, covers, matches, dtypes,
                otherRowEvents, divergences.size());

        if (!divergences.isEmpty()) {
            fail("row " + row + " (" + covers + "): " + divergences.size()
                    + " described samples differ from their fresh-storage descriptions:\n"
                    + String.join("\n", divergences));
        }
        if (matches == 0) {
            fail("row " + row + " (" + covers + "): no SAMPLE_DESCRIBE_EQUIVALENCE event for the row. The sweep"
                    + " described nothing on borrowed storage (cells already cached in this JVM, or a workspace-bound"
                    + " default context), so nothing was compared");
        }
    }
}
