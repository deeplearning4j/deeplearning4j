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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.lang.ref.WeakReference;
import java.util.Collections;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A plan that reached the frozen phase bakes TAD pointers into its kernel argument tables (and, on CUDA, into its
 * captured graphs), so InferenceSession must not clear the TAD cache while the plan can still be replayed. The plan
 * lives in its graph's native plan cache, which outlives the executor that froze it: closing that executor, or
 * dropping it without close(), must leave {@link DynamicShapePlanExecutor#hasFrozenPlans()} raised until the cache
 * itself is destroyed by closing or collecting the graph.
 */
@Slf4j
public class DspFrozenPlanTadGuardTest {

    /** Executions of one shape: enough for the plan to freeze and replay. */
    private static final int STEPS = 15;

    private boolean dynamicShapePlanEnabled;

    @BeforeEach
    void enableDynamicShapePlan() {
        dynamicShapePlanEnabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @AfterEach
    void restoreDynamicShapePlan() {
        InferenceSession.setDynamicShapePlanEnabled(dynamicShapePlanEnabled);
        Nd4j.getExecutioner().commit();
    }

    @Test
    void closedExecutorLeavesTheGuardToItsCache() {
        reclaim();
        int before = NativePlanCacheOwner.frozenCacheCount();
        SameDiff sd = frozenGraph();
        try {
            assertEquals(before + 1, NativePlanCacheOwner.frozenCacheCount(),
                    "the cache holding the frozen plan must be counted");
            DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
            assertNotNull(executor);
            executor.close();
            assertEquals(before + 1, NativePlanCacheOwner.frozenCacheCount(),
                    "closing the executor leaves the frozen plan in its graph's cache");
            assertTrue(DynamicShapePlanExecutor.hasFrozenPlans(), "the TAD cache must stay guarded");
        } finally {
            sd.close();
        }
        assertEquals(before, NativePlanCacheOwner.frozenCacheCount(),
                "closing the graph destroys its cache, and the frozen plan with it");
    }

    @Test
    void collectedExecutorLeavesTheGuardToItsCache() {
        reclaim();
        int before = NativePlanCacheOwner.frozenCacheCount();
        WeakReference<SameDiff> graph = frozenGraphOutlivingItsExecutor(before);
        reclaim();
        log.info("[FROZEN_TAD_GUARD] graph collected: {}, frozen plan caches {} -> {}", graph.get() == null,
                before, NativePlanCacheOwner.frozenCacheCount());
        assertNull(graph.get(), "a graph dropped without close() must be collectable");
        assertEquals(before, NativePlanCacheOwner.frozenCacheCount(),
                "collecting the graph destroys its cache, and the frozen plan with it");
    }

    /**
     * Freezes a graph's plan, drops its executor without close() and checks that the guard holds while the graph
     * lives and that the graph's next executor still runs the cached plan correctly.
     *
     * @return the graph; the caller retains no strong reference to it
     */
    private static WeakReference<SameDiff> frozenGraphOutlivingItsExecutor(int before) {
        SameDiff sd = frozenGraph();
        WeakReference<DynamicShapePlanExecutor> executor =
                new WeakReference<>(sd.getOrCreateSession().getDynamicShapePlanExecutor());
        assertNotNull(executor.get());
        sd.getSessions().clear();
        reclaim();
        assertNull(executor.get(), "an executor dropped without close() must be collectable");
        assertEquals(before + 1, NativePlanCacheOwner.frozenCacheCount(),
                "the collected executor's frozen plan stays in its graph's cache");
        assertTrue(DynamicShapePlanExecutor.hasFrozenPlans(), "the TAD cache must stay guarded");

        INDArray in = Nd4j.rand(DataType.FLOAT, 2, 8);
        INDArray out = sd.output(Collections.singletonMap("x", in), "out").get("out");
        assertTrue(expected(sd, in).equalsWithEps(out, 1e-5),
                "the graph's next executor computed " + out + " for " + in);
        assertEquals(before + 1, NativePlanCacheOwner.frozenCacheCount(),
                "the graph's next executor uses the same cache");
        return new WeakReference<>(sd);
    }

    /** {@code out = x W + b}, executed until its native plan is frozen. */
    private static SameDiff frozenGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 8);
        SDVariable w = sd.var("W", Nd4j.rand(DataType.FLOAT, 8, 4));
        SDVariable b = sd.var("b", Nd4j.rand(DataType.FLOAT, 4));
        x.mmul(w).add("out", b);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        for (int step = 0; step < STEPS; step++) {
            INDArray in = Nd4j.rand(DataType.FLOAT, 2, 8);
            INDArray out = sd.output(Collections.singletonMap("x", in), "out").get("out");
            assertTrue(expected(sd, in).equalsWithEps(out, 1e-5),
                    "step " + step + " computed " + out + " for " + in);
        }
        assertTrue(sd.dsp().lifecycleSnapshot().isShapesFrozenOrReplaying(),
                "the plan never froze in " + STEPS + " executions");
        return sd;
    }

    private static INDArray expected(SameDiff sd, INDArray in) {
        return in.mmul(sd.getVariable("W").getArr()).addRowVector(sd.getVariable("b").getArr());
    }

    /** Collect, free what collection found. */
    private static void reclaim() {
        for (int i = 0; i < 3; i++) {
            System.gc();
        }
        Nd4j.getDeallocatorService().forceFlushAll();
        Nd4j.getExecutioner().commit();
    }
}
