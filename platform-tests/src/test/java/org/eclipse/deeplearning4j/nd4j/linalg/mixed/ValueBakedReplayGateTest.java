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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Pow;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0159 item E: the one shared replay-safety gate for value-read delegation inputs. The core marks
 * every input whose host VALUE a vendor reads ("broadcast" SINGLE_ELEMENT for pow's exponent, "clamp_bound_inputs",
 * "value_baked_inputs" for an RNN's sequence lengths) and, separately, which of them the plan proved stable
 * ("value_stable_inputs", from SlotOperand::valuesKeyed). DelegationBackend.cpp's valueBakedReplayRejection declines,
 * centrally, a vendor whose artifact replays without re-running host code (cuDNN / MIOpen while the call is captured)
 * on any unstable value-read input; a vendor that re-runs on every call (oneDNN, ACL, Accelerate) reads the current
 * value each time and is never declined by it.
 */
@Isolated("Toggles the process-wide helper switch and native op timing")
public class ValueBakedReplayGateTest {

    /**
     * The oneDNN pow row admits every call, whatever the operand values, so the helper-ran assertions below hold for
     * each exponent used here.
     */
    private static INDArray base() {
        return Nd4j.createFromArray(new float[]{0.5f, 1.25f, 2.0f, 3.5f, 0.75f, 1.6f}).reshape(2, 3);
    }

    private static void assertClose(INDArray expected, INDArray actual, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape mismatch");
        float[] e = expected.toFloatVector();
        float[] a = actual.toFloatVector();
        for (int i = 0; i < e.length; i++)
            assertEquals(e[i], a[i], Math.max(1e-6f, Math.abs(e[i]) * 1e-6f), what + " @ " + i);
    }

    /**
     * (a) oneDNN pow with a runtime scalar exponent: two eager executions with the same shapes but different exponent
     * values must each follow their own value -- the artifact cache is keyed on the value-baked bits
     * (valueBakedCacheKeySuffix), and the replay gate never declines oneDNN, so the helper runs both times.
     */
    @Test
    void oneDnnPowFollowsARuntimeExponentAcrossCalls() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        final boolean oneDnn = DelegationHelperProbe.buildDeclares("HAVE_ONEDNN");
        INDArray x = base();
        for (float exponent : new float[]{2.0f, 0.5f, 3.0f}) {
            INDArray e = Nd4j.scalar(exponent);
            INDArray nativeOut = DelegationHelperProbe.withHelpers(false, () -> Nd4j.exec(new Pow(x, e))[0].dup());
            INDArray[] helperOut = new INDArray[1];
            // Engine-specific: the claim is that the oneDNN row ran, so an MLIR (or any other engine's) helper
            // taking the call must not satisfy it.
            boolean ran = DelegationHelperProbe.helperRanOn("Pow", HelperEngineTiming.ONEDNN,
                    () -> helperOut[0] = DelegationHelperProbe.withHelpers(true, () -> Nd4j.exec(new Pow(x, e))[0].dup()));
            assertEquals(oneDnn, ran, "pow exponent " + exponent + ": the oneDNN-engine helper "
                    + (oneDnn ? "never ran" : "ran"));
            assertClose(nativeOut, helperOut[0], "pow exponent " + exponent);
        }
    }

    /**
     * (a) The same, through one SameDiff plan executed twice with the exponent fed as a placeholder: the second
     * execution's result follows the second value, never the first call's baked exponent.
     */
    @Test
    void samePlanFollowsAPlaceholderExponentAcrossExecutions() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        DelegationHelperProbe.withHelpers(true, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3);
            SDVariable e = sd.placeHolder("e", DataType.FLOAT);
            SDVariable out = sd.math().pow("out", x, e);
            INDArray xv = base();
            for (float exponent : new float[]{2.0f, 3.0f, 0.5f}) {
                Map<String, INDArray> feed = new HashMap<>();
                feed.put("x", xv);
                feed.put("e", Nd4j.scalar(exponent));
                INDArray actual = sd.outputSingle(feed, out.name());
                INDArray expected = DelegationHelperProbe.withHelpers(false,
                        () -> Nd4j.exec(new Pow(xv, Nd4j.scalar(exponent)))[0].dup());
                assertClose(expected, actual, "plan pow exponent " + exponent);
            }
            return null;
        });
    }

    /**
     * (b) Unit-level: valueBakedReplayRejection's contract on synthetic calls (DerivedDelegationHelper.cpp's
     * checkValueGate -- a replaying vendor declines an unstable value-read input and admits a stable one; a
     * re-running vendor is never declined) and every vendor row's api being enumerated by its own device are KernelSpec
     * catalog checks; a violation is a catalog issue, never a silent native fall-back.
     */
    @Test
    void sharedValueGateAndDelegationRegistrationAreCatalogChecked() {
        // Delegation registration defects are registration issues (crossCheckKernelSpecCatalogRegistration).
        String report = Nd4j.getNativeOps().kernelSpecCatalogRegistrationReport();
        assertFalse(report.contains("[DELEGATION_VALUE_GATE_SELF_CHECK]"),
                "the shared value-read replay gate disagrees with its contract:\n" + report);
        assertFalse(report.contains("[DELEGATION_API_NOT_ENUMERATED]"),
                "a delegation row names an api its own vendor device does not enumerate:\n" + report);
        assertFalse(report.contains("[DELEGATION_ROW_SHADOWED_BY_HAND_HELPER]"),
                "a derived delegation row is shadowed by a hand-written helper on the same (op, engine):\n" + report);
        assertFalse(report.contains("[DELEGATION_ROW_SAMPLE_DECLINED]"),
                "a derived delegation row declines its own registration sample end-to-end:\n" + report);
    }
}
