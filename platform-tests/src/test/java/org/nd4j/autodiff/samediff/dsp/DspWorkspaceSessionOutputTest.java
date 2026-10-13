/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional information
 *  * regarding copyright ownership.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.nd4j.autodiff.samediff.dsp;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.samediff.internal.memory.WorkspaceSessionMemMgr;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Collections;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression for DSP outputs produced under a workspace-backed session.
 *
 * <p>DSP results belong to the caller, or in direct mode to the executor's zero-copy output
 * cache, so the native executor must allocate its readbacks outside the session workspace.
 * Allocated inside it, every requested output trained the FIRST_LOOP workspace to its own size
 * (2.7 GB for one VLM prefill), was copied a second time to detach it, and in direct mode left
 * the zero-copy cache pointing into workspace memory that the next call recycles.
 */
@Tag("dsp")
public class DspWorkspaceSessionOutputTest {

    private static final String INPUT = "x";
    private static final String OUTPUT = "activated";
    private static final int ROWS = 16;
    private static final int FEATURES = 64;
    private static final int UNITS = 32768;
    /** One requested output. A session workspace that learned this size held a readback. */
    private static final long OUTPUT_BYTES = (long) ROWS * UNITS * Float.BYTES;
    private static final long SESSION_WORKSPACE_BYTES = 64L * 1024;
    private static final int RUNS = 8;

    private SameDiff sameDiff;
    private WorkspaceSessionMemMgr memMgr;
    private INDArray weights;

    @BeforeEach
    public void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @AfterEach
    public void tearDown() {
        if (sameDiff != null) {
            sameDiff.close();
            sameDiff = null;
        }
        if (memMgr != null) {
            // SameDiff.close() has already closed the session's manager; a second close is a no-op.
            memMgr.close();
            memMgr = null;
        }
        Nd4j.getExecutioner().commit();
    }

    @Test
    public void testOutputIsDetachedWithoutTrainingSessionWorkspace() {
        sameDiff = buildGraph();
        INDArray previous = null;
        INDArray previousExpected = null;
        for (int run = 0; run < RUNS; run++) {
            INDArray input = input(run);
            INDArray expected = expected(input);
            INDArray actual = sameDiff.output(Collections.singletonMap(INPUT, input), OUTPUT).get(OUTPUT);

            assertNotNull(actual, "run " + run + " returned a null output");
            assertTrue(expected.equalsWithEps((Object) actual, 1e-4), "run " + run + " returned wrong values");
            assertFalse(actual.isAttached(), "run " + run + " returned an array attached to the session workspace");
            assertSame(actual, sameDiff.getArrForVarName(OUTPUT),
                    "run " + run + ": getArr() and the returned map must hold the same detached array");
            if (previous != null) {
                assertTrue(previousExpected.equalsWithEps((Object) previous, 1e-4),
                        "run " + run + " overwrote the output returned by the previous run");
            }
            assertSessionWorkspaceSmall("run " + run);
            previous = actual;
            previousExpected = expected;
        }
        assertTrue(DspPlanAssertions.getTotalGraphReplays(sameDiff) > 0,
                "the plan never replayed, so the steady-state readback was not exercised");
    }

    @Test
    public void testDirectOutputReusesCacheOutsideSessionWorkspace() {
        sameDiff = buildGraph();
        INDArray input = Nd4j.create(DataType.FLOAT, ROWS, FEATURES);
        INDArray previous = null;
        boolean previousStartedFrozen = false;
        int reusedOutputs = 0;
        for (int run = 0; run < RUNS; run++) {
            input.assign(input(run));
            Nd4j.getExecutioner().commit();
            INDArray expected = expected(input);
            boolean startedFrozen = sameDiff.isDspShapesFrozen();
            INDArray actual = sameDiff.outputDirect(Collections.singletonMap(INPUT, input), OUTPUT).get(OUTPUT);

            assertNotNull(actual, "run " + run + " returned a null output");
            assertTrue(expected.equalsWithEps((Object) actual, 1e-4), "run " + run + " returned wrong values");
            assertFalse(actual.isAttached(), "run " + run + " returned an array attached to the session workspace");
            if (previousStartedFrozen && startedFrozen) {
                // Frozen direct calls return the zero-copy cache by reference. An attached cache
                // entry is detached (copied) on every return instead, while the cache itself keeps
                // being written into recycled workspace memory.
                assertSame(previous, actual, "run " + run + " did not return the cached output");
                reusedOutputs++;
            }
            assertSessionWorkspaceSmall("run " + run);
            if (run == 0) {
                // A decode loop freezes the plan after its first step.
                sameDiff.setDspShapesFrozen(true);
            }
            previous = actual;
            previousStartedFrozen = startedFrozen;
        }
        assertTrue(reusedOutputs >= 2, "only " + reusedOutputs + " frozen calls returned the cached output");
    }

    /** The session workspace must survive every call without learning the size of an output. */
    private void assertSessionWorkspaceSmall(String context) {
        String workspaceId = memMgr.getWorkspaceId();
        assertTrue(Nd4j.getWorkspaceManager().checkIfWorkspaceExists(workspaceId),
                context + ": the session workspace was destroyed");
        MemoryWorkspace workspace = Nd4j.getWorkspaceManager().getWorkspaceForCurrentThread(workspaceId);
        assertTrue(workspace.getMaxCycleAllocations() < OUTPUT_BYTES,
                context + ": the session workspace allocated " + workspace.getMaxCycleAllocations()
                        + " bytes in one call; one output readback is " + OUTPUT_BYTES);
        assertTrue(workspace.getCurrentSize() < OUTPUT_BYTES,
                context + ": the session workspace grew to " + workspace.getCurrentSize() + " bytes");
    }

    private SameDiff buildGraph() {
        SameDiff graph = SameDiff.create();
        WorkspaceSessionMemMgr sessionMemMgr = new WorkspaceSessionMemMgr(SESSION_WORKSPACE_BYTES);
        memMgr = sessionMemMgr;
        graph.bindInferenceFactory(sd -> new InferenceSession(sd, sessionMemMgr));
        graph.setDspAutoCompileEnabled(true);
        graph.setDspNativeAutoCompileEnabled(true);
        graph.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);

        weights = Nd4j.linspace(DataType.FLOAT, -1.0, 2.0 / (FEATURES * UNITS), (long) FEATURES * UNITS)
                .reshape(FEATURES, UNITS);
        SDVariable input = graph.placeHolder(INPUT, DataType.FLOAT, ROWS, FEATURES);
        SDVariable projected = graph.mmul("projected", input, graph.var("weights", weights));
        graph.nn.relu(OUTPUT, projected, 0);
        graph.setOutputs(OUTPUT);
        return graph;
    }

    /** Eager reference: a second SameDiff session would share this thread's session workspace. */
    private INDArray expected(INDArray input) {
        return Transforms.relu(input.mmul(weights));
    }

    private static INDArray input(int run) {
        return Nd4j.linspace(DataType.FLOAT, -0.5 + 0.05 * run, 1.0 / (ROWS * FEATURES), ROWS * FEATURES)
                .reshape(ROWS, FEATURES);
    }
}
