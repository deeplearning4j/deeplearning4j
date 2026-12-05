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
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Every platform helper registered for a canonical row, on every helper engine of the backend under
 * test, writes what the row's native kernel writes.
 *
 * <p>The cases are not listed here. The native sweep ({@code graph/reference/DelegationValueSweep.h},
 * {@code NativeOps#kernelSpecDelegationValueSweepReport}) takes them from the helper registrations
 * themselves: each registered helper at every dtype native admits for its row, every sample shape the
 * reference harness builds (the probe, one-element and odd extents, and for a binary row a broadcast
 * and a one-element operand), a convolution's optional bias, three value classes per shape (ordinary
 * values, the ends of the storage type, non-finite values), the call with every optional scalar left
 * at its default, and the probe with one input or one output retyped to each other type the op admits
 * there. Each cell runs the op twice through {@code DeclarableOp::execute}, with every helper engine
 * disabled and with only the helper's engine enabled, and compares the two results element by element.
 * Every cell a helper admits runs its vendor kernel, including one that approximates native's libm,
 * and is compared the same way.
 * A helper added later is swept without a test being written for it.
 *
 * <p>A cell the helper declines is a call native computes, and carries no comparison. A vendor
 * kernel that differs from native on part of the input domain runs every call whose operands touch that
 * part, so the ends of the storage type and the non-finite values are cells it runs like any other:
 * each is compared to native's bits by {@link #everyRegisteredHelperWritesWhatNativeWrites}; no helper
 * repairs what it wrote.
 *
 * <p>Isolated: the sweep replaces the process's disabled-helper-engine set while it runs.
 */
@Isolated
public class DelegationValueSweepTest {

    /** The sweep's report, run once for the class: every test below reads it. */
    private static String sweepReport;

    private static synchronized String sweepReport() {
        if (sweepReport == null) sweepReport = Nd4j.getNativeOps().kernelSpecDelegationValueSweepReport("");
        return sweepReport;
    }

    private static final Pattern SWEEP = Pattern.compile(
            "^DELEGATION_VALUE_SWEEP helpers=(\\d+) cells=(\\d+) ran=(\\d+) retyped=(\\d+) approximate=(\\d+)"
                    + " millis=(\\d+)$",
            Pattern.MULTILINE);

    private static final Pattern CELL = Pattern.compile(
            "^DELEGATION_VALUE (\\S+) (\\S+) (\\S+) (\\S+) (\\S+) (\\S+)(?: (.*))?$", Pattern.MULTILINE);

    private static final Pattern SUMMARY = Pattern.compile(
            "^DELEGATION_VALUE_(?:ROW|UNREACHED|DECLINES|TOTALS|SWEEP|ERROR) .*$", Pattern.MULTILINE);

    /** The verdicts of a cell in which a helper took a call and did not do what native does. */
    private static final Set<String> DEFECTS = new LinkedHashSet<>(Arrays.asList(
            "MISMATCH", "HELPER_THREW", "INPUT_MODIFIED", "ADMITTED_NOT_RUN"));

    @Test
    void everyRegisteredHelperWritesWhatNativeWrites() {
        String report = sweepReport();
        Matcher error = Pattern.compile("^DELEGATION_VALUE_ERROR (.*)$", Pattern.MULTILINE).matcher(report);
        if (error.find()) fail("the value sweep did not complete: " + error.group(1));
        Matcher sweep = SWEEP.matcher(report);
        assertTrue(sweep.find(), "the value sweep report carries no DELEGATION_VALUE_SWEEP line:\n" + report);

        // The whole worklist in the log, whatever the verdict below: rounding and approximation
        // distances, decline reasons and rows no sample reached are read there.
        Matcher summary = SUMMARY.matcher(report);
        while (summary.find()) System.out.println(summary.group());

        List<String> defects = new ArrayList<>();
        Matcher cell = CELL.matcher(report);
        while (cell.find()) {
            System.out.println(cell.group());
            if (DEFECTS.contains(cell.group(6))) defects.add(cell.group());
        }

        int helpers = Integer.parseInt(sweep.group(1));
        int ran = Integer.parseInt(sweep.group(3));
        assertTrue(helpers == 0 || ran > 0, helpers + " helper(s) are registered and none ran in any cell: "
                + sweep.group());
        if (!defects.isEmpty()) {
            fail(defects.size() + " cell(s) in which a helper took the call and did not write what native writes ("
                    + sweep.group() + ")\n  " + String.join("\n  ", defects));
        }
    }

    /** One resolved helper call of a sweep cell: engine, row, dtype, shape variant, value class, then the facts. */
    private static final Pattern RESOLUTION = Pattern.compile(
            "^DELEGATION_RESOLUTION (\\S+) (\\S+) (\\S+) (\\S+) (\\S+) fingerprint=(\\S+) describedValues=(\\d+)"
                    + " declaredControls=(\\d+) valueBaked=([01])$",
            Pattern.MULTILINE);

    /**
     * A derived-delegation helper resolves a call from the call's layout, arguments and declared
     * controls, never from its data. {@code resolveDelegationCall} builds its invocation with
     * SOURCE_PLACEHOLDER so that no operand is a value an artifact may bake in; the description must then
     * read the values of declared controls only (SOURCE_CONSTANT or declared shape-value inputs), and two
     * calls that differ only in their data must resolve the same call, the same artifact fingerprint.
     *
     * <p>The sweep runs every helper's sample at three value classes over identical layouts, so the cells
     * of one (engine, row, dtype, shape variant) differ only in data. A call that carries an ADR-0159
     * value-baked operand (a SINGLE_ELEMENT broadcast, a clamp bound, a value_baked_inputs operand) is
     * keyed by that value on purpose and is excluded from the fingerprint check, not from the value-read
     * check.
     *
     * <p>The vendor primitive runs after the resolution and reads its operands' data by design. That read
     * belongs to the primitive's execution, not to the resolved call, so the fingerprints and value reads
     * compared here are the resolution's alone.
     */
    @Test
    void delegationAdmissionReadsOnlyDeclaredControlValues() {
        String report = sweepReport();
        Matcher error = Pattern.compile("^DELEGATION_VALUE_ERROR (.*)$", Pattern.MULTILINE).matcher(report);
        if (error.find()) fail("the value sweep did not complete: " + error.group(1));
        Matcher sweep = SWEEP.matcher(report);
        assertTrue(sweep.find(), "the value sweep report carries no DELEGATION_VALUE_SWEEP line:\n" + report);

        List<String> dataReads = new ArrayList<>();
        Map<String, Map<String, String>> fingerprints = new LinkedHashMap<>();
        Map<String, String> lines = new LinkedHashMap<>();
        int resolutions = 0;
        Matcher resolution = RESOLUTION.matcher(report);
        while (resolution.find()) {
            resolutions++;
            String line = resolution.group();
            int described = Integer.parseInt(resolution.group(7));
            int controls = Integer.parseInt(resolution.group(8));
            if (described > controls) dataReads.add(line);
            if (!"1".equals(resolution.group(9))) {
                String group = resolution.group(1) + " " + resolution.group(2) + " " + resolution.group(3) + " "
                        + resolution.group(4);
                fingerprints.computeIfAbsent(group, k -> new LinkedHashMap<>())
                        .put(resolution.group(5), resolution.group(6));
                lines.merge(group, line, (a, b) -> a + "\n    " + b);
            }
        }

        int ran = Integer.parseInt(sweep.group(3));
        assertTrue(ran == 0 || resolutions > 0, ran + " cell(s) ran a helper and no DELEGATION_RESOLUTION line was"
                + " reported: the sweep does not record admission (" + sweep.group() + ")");

        List<String> unstable = new ArrayList<>();
        for (Map.Entry<String, Map<String, String>> group : fingerprints.entrySet()) {
            if (new LinkedHashSet<>(group.getValue().values()).size() > 1)
                unstable.add(group.getKey() + "\n    " + lines.get(group.getKey()));
        }
        List<String> failures = new ArrayList<>();
        if (!dataReads.isEmpty())
            failures.add(dataReads.size() + " resolution(s) read the values of operands that are not declared"
                    + " controls:\n  " + String.join("\n  ", dataReads));
        if (!unstable.isEmpty())
            failures.add(unstable.size() + " (engine, row, dtype, shape) group(s) resolved a different call"
                    + " fingerprint for different data:\n  " + String.join("\n  ", unstable));
        if (!failures.isEmpty()) fail(String.join("\n", failures));
    }
}
