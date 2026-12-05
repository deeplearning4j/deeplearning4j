/*
 *  ******************************************************************************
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
package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.tests.extensions.DiagnosticsProperties;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor.NativeExecutionBinding;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Regression test for {@link InGraphKvState#closeExecutionLeases()}'s retry-preserving
 * semantics: per its javadoc, "a failed release keeps its lease, so the call can be retried."
 *
 * <p>Exercises the real contract precisely rather than the naive assumption that each lease
 * fails or succeeds independently: {@code closeExecutionLeases()} has no try/catch between its
 * two releases (the MTP repair and repair-batch leases), so a failure in the repair close
 * propagates immediately and the repair-batch lease is never even attempted on that call.</p>
 */
public class TestInGraphKvStateExecutionLeaseRetry {

    private DiagnosticsProperties diagnosticsProperties;

    @BeforeEach
    void setUp() {
        // Defaults only; tearDown clears only what this set, so an operator's value survives (INC-c5fa1c56be30).
        diagnosticsProperties = DiagnosticsProperties.defaults()
                .ifAbsent(ND4JSystemProperties.DSP_DIAGNOSTICS, "ALL");
    }

    @AfterEach
    void tearDown() {
        if (diagnosticsProperties != null) {
            diagnosticsProperties.close();
            diagnosticsProperties = null;
        }
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    private SameDiff buildGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 8);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, 8, 8).muli(0.02));
        sd.mmul("y", x, w);
        sd.setOutputs("y");
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);
        return sd;
    }

    @Test
    @DisplayName("A failing MTP repair close leaves the repair-batch lease untouched; retry drains both")
    void closeExecutionLeasesPreservesUntouchedLeasesThenDrainsOnRetry() {
        SameDiff sd = buildGraph();
        try (INDArray input = Nd4j.randn(DataType.FLOAT, 1, 8)) {
            try {
                Map<String, INDArray> inputs = Map.of("x", input);
                // Warm up through DSP so captureNativeExecutionBinding() has a completed
                // execution to lease from.
                for (int i = 0; i < 3; i++) {
                    sd.output(inputs, "y");
                }

                DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
                assertNotNull(executor, "DSP executor should exist after warmup");

                // Capture both bindings before activating either: once one becomes active via
                // beginNativeUse(), captureNativeExecutionBinding() refuses to run again until
                // that binding completes its native use.
                NativeExecutionBinding repairBinding = executor.captureNativeExecutionBinding();
                NativeExecutionBinding repairBatchBinding = executor.captureNativeExecutionBinding();

                InGraphKvState state = new InGraphKvState();
                state.mtpRepairBinding = repairBinding;
                state.mtpRepairBatchBinding = repairBatchBinding;

                // Force the repair binding's close() to fail deterministically: an unmatched
                // beginNativeUse() makes close() throw "Complete native use before closing
                // binding" (DynamicShapePlanExecutor.NativeExecutionBinding#close) — the same
                // sanctioned, pure-Java technique used by
                // DspMultiPlanShapeSwitchTest#assertBoundNativeOutputs.
                repairBinding.beginNativeUse();

                assertThrows(IllegalStateException.class, state::closeExecutionLeases);

                // Real contract: no try/catch separates the two releases, so the failure
                // propagates before the repair-batch lease is ever reached. Both leases are
                // still exactly what they were — not "attempted and also failed".
                assertSame(repairBinding, state.mtpRepairBinding,
                        "failed close must keep its own lease so the call can be retried");
                assertSame(repairBatchBinding, state.mtpRepairBatchBinding,
                        "the repair-batch lease must be untouched while the repair close is still failing");

                // Clear the forced failure and retry: the same call must now drain both.
                repairBinding.completeNativeUse();
                assertDoesNotThrow(state::closeExecutionLeases);

                assertNull(state.mtpRepairBinding, "retry must release the repair lease");
                assertNull(state.mtpRepairBatchBinding, "retry must release the repair-batch lease");
            } finally {
                sd.close();
            }
        }
    }
}
