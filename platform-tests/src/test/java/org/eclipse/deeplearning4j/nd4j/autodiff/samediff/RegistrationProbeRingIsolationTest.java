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
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A vendor's derived helpers are resolved per op on the first helper lookup that names the op (ADR-0155): the
 * registration probes describe and dispatch a throwaway sample at every declared dtype, inside whichever call looked
 * the helper up -- often a plan's first execute. Those probes are not that call's events. Their DataBuffer churn
 * (tens of thousands of MEMORY events in one first execute) wrapped the plan-execution ring and evicted the plan's own
 * events. The ring withholds them now (RegistrationProbeDiagnosticsScope.h); the report counts them under
 * {@code registrationProbeEventsWithheld}, and the probe's begin/end attribution markers stay.
 *
 * <p>Registration runs once per process, so the probing branch is proven in a JVM of its own
 * ({@code -Dtest=RegistrationProbeRingIsolationTest}); in a shared fork an earlier lookup may already have resolved
 * the op.
 */
class RegistrationProbeRingIsolationTest {

    private static final Pattern WITHHELD_MEMORY =
            Pattern.compile("\"registrationProbeEventsWithheld\": \\{[^}]*\"MEMORY\": (\\d+)");

    @Test
    void registrationProbesNeverRecordIntoThePlanExecutionRing() {
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        env.allowHelpers(true);
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.MEMORY)) {
            DspDiagnostics.clear();
            // maxpool2d has derived vendor rows (oneDNN): its first helper lookup resolves them.
            INDArray input = Nd4j.linspace(1, 16, 16, DataType.FLOAT).reshape(1, 1, 4, 4);
            Nd4j.exec(DynamicCustomOp.builder("maxpool2d").addInputs(input)
                    .addIntegerArguments(2, 2, 2, 2, 0, 0, 1, 1, 0, 0, 0).build());
            String report = DspDiagnostics.getJsonReport();
            assertTrue(report.contains("\"registrationProbeEventsWithheld\""),
                    "the report does not account for withheld registration probe events: " + report);
            if (report.contains("catalog registration probe begin")) {
                Matcher withheld = WITHHELD_MEMORY.matcher(report);
                assertTrue(withheld.find() && Long.parseLong(withheld.group(1)) > 0,
                        "registration probes ran but none of their MEMORY events was withheld from the ring: "
                                + report);
            }
        } finally {
            env.allowHelpers(helpersWereAllowed);
        }
    }
}
