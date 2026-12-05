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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanDiskCache;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanCompiler;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.autodiff.samediff.execution.ForwardExecutionDAG;
import org.nd4j.autodiff.samediff.execution.ForwardExecutionDAGBuilder;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

/**
 * Regression test for the DSP plan disk cache MODEL IDENTITY key collision
 * (issue 470).
 *
 * <p>{@link DspPlanDiskCache#computeModelIdentityHash(java.util.Set, String[],
 * DynamicShapeSlot[])} used to hash only the sorted requested output names,
 * the external input keys, and the slot count. Two structurally different
 * graphs that happen to share all three of
 * those (same output name, same external inputs, same slot count, but
 * different ops/args/wiring) collided on the same {@code dsp_model_<hash>.idx}
 * file. Evidence: {@code DenseOpOutputTest} compiles an
 * {@code add_scalar(permute(reshape(x)))} graph and a
 * {@code mul_scalar(slice(reshape(x)))} graph that both output "out" from a
 * single external input "x" in exactly 3 slots; both mapped to
 * {@code dsp_model_fe1855c78c10e9d3}, so every other load fetched the other
 * graph's bytes, failed the downstream byte-identity check, and silently paid
 * a full recompile every time ("disk cache plan STALE" churn).
 *
 * <p>The fix folds a deterministic structural fingerprint of every slot (op
 * name, frozen arguments, input/output wiring) into the identity hash, so only
 * graphs that would actually compile to the same plan bytes can still share a
 * key.
 */
@Tag(TagNames.SAMEDIFF)
@DisplayName("DSP plan disk cache model identity key (structural collision regression)")
public class DspPlanDiskCacheModelIdentityTest {

    /** add_scalar(permute(reshape(x))) -> "out"; 1 external input ("x"), 3 slots. */
    private static DynamicShapePlan buildAddPermutePlan() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 4);
        SDVariable r = sd.reshape("r", x, 2, 2, 2);
        SDVariable p = sd.permute("p", r, 0, 2, 1);
        p.add("out", 1.0);
        sd.setOutputs("out");
        return compilePlan(sd, "out");
    }

    /** mul_scalar(slice(reshape(x))) -> "out"; 1 external input ("x"), 3 slots. */
    private static DynamicShapePlan buildMulSlicePlan() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 4);
        SDVariable r = sd.reshape("r", x, 2, 2, 2);
        SDVariable sl = sd.slice("sl", r, new int[]{0, 0, 0}, 2, 1, 2);
        sl.mul("out", 2.0);
        sd.setOutputs("out");
        return compilePlan(sd, "out");
    }

    private static DynamicShapePlan compilePlan(SameDiff sd, String... outputs) {
        List<String> outputList = Arrays.asList(outputs);
        ForwardExecutionDAG dag = new ForwardExecutionDAGBuilder(sd).buildForwardDAG(outputList);
        DynamicShapePlan plan = DynamicShapePlanCompiler.compile(sd, dag, new HashSet<>(outputList));
        assertNotNull(plan, "DynamicShapePlanCompiler.compile() returned null — this test's graph must "
                + "compile to a DSP plan for the model-identity regression to be meaningful");
        return plan;
    }

    /** Op names in execution order, for a slot-ordering-independent structural sanity check. */
    private static String opNameSequence(DynamicShapePlan plan) {
        StringBuilder sb = new StringBuilder();
        for (var slot : plan.getSlots()) {
            sb.append(slot.getOpName()).append('>');
        }
        return sb.toString();
    }

    @Test
    @DisplayName("structurally different graphs sharing outputs/inputs/slot-count must get different identity hashes")
    void testStructurallyDifferentGraphsGetDifferentIdentityHash() {
        Nd4j.getEnvironment();

        DynamicShapePlan planA = buildAddPermutePlan();
        DynamicShapePlan planB = buildMulSlicePlan();

        // Sanity: confirm this actually exercises the collision scenario — same
        // requested outputs, same external input keys, same slot count. If any
        // of these differ, the test is not reproducing the reported bug.
        assertEquals(planA.getRequestedOutputs(), planB.getRequestedOutputs(),
                "both plans must request the same output name ('out') to reproduce the collision");
        assertArrayEquals(planA.getExternalInputKeys(), planB.getExternalInputKeys(),
                "both plans must share the same external input keys ('x') to reproduce the collision");
        assertEquals(planA.getSlots().length, planB.getSlots().length,
                "both plans must compile to the same slot count (3) to reproduce the collision");
        assertNotEquals(opNameSequence(planA), opNameSequence(planB),
                "the plans must differ structurally (permute/add_scalar vs slice/mul_scalar) for this to be "
                        + "a meaningful test");

        long hashA = DspPlanDiskCache.computeModelIdentityHash(
                planA.getRequestedOutputs(), planA.getExternalInputKeys(), planA.getSlots());
        long hashB = DspPlanDiskCache.computeModelIdentityHash(
                planB.getRequestedOutputs(), planB.getExternalInputKeys(), planB.getSlots());

        assertNotEquals(hashA, hashB,
                "structurally different graphs (add_scalar/permute vs mul_scalar/slice) that share output "
                        + "names, external input keys and slot count must not collide on the same model "
                        + "identity hash — a collision here means one graph's disk-cached plan would be "
                        + "loaded and executed in place of the other's");
    }

    @Test
    @DisplayName("the same graph compiled twice (simulating separate JVMs) must yield the same identity hash")
    void testSameGraphCompiledTwiceYieldsSameHash() {
        Nd4j.getEnvironment();

        DynamicShapePlan planFirstCompile = buildAddPermutePlan();
        DynamicShapePlan planSecondCompile = buildAddPermutePlan();

        long hash1 = DspPlanDiskCache.computeModelIdentityHash(
                planFirstCompile.getRequestedOutputs(), planFirstCompile.getExternalInputKeys(),
                planFirstCompile.getSlots());
        long hash2 = DspPlanDiskCache.computeModelIdentityHash(
                planSecondCompile.getRequestedOutputs(), planSecondCompile.getExternalInputKeys(),
                planSecondCompile.getSlots());

        assertEquals(hash1, hash2,
                "the same model compiled independently (simulating two different JVMs) must produce the "
                        + "same identity hash — this is what allows cross-JVM plan reuse without recompiling");

        // Calling it again on the same plan instance must be stable (pure function,
        // no per-JVM/non-deterministic state such as object identity hash codes).
        long hash1Again = DspPlanDiskCache.computeModelIdentityHash(
                planFirstCompile.getRequestedOutputs(), planFirstCompile.getExternalInputKeys(),
                planFirstCompile.getSlots());
        assertEquals(hash1, hash1Again, "computeModelIdentityHash must be deterministic for a fixed plan");
    }

    @Test
    @DisplayName("disk model-identity index must not thrash between structurally different graphs (end-to-end)")
    void testDiskIndexDoesNotThrashBetweenStructurallyDifferentGraphs(@TempDir Path tempDir) {
        Nd4j.getEnvironment();

        String prevDir = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_DIR);
        System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_DIR, tempDir.toString());
        try {
            DynamicShapePlan planA = buildAddPermutePlan();
            DynamicShapePlan planB = buildMulSlicePlan();

            byte[] serializedA = planA.serialize();
            byte[] serializedB = planB.serialize();
            assertNotNull(serializedA);
            assertNotNull(serializedB);

            long structureHashA = DynamicShapePlan.computeStructureHash(serializedA);
            long structureHashB = DynamicShapePlan.computeStructureHash(serializedB);

            DspPlanDiskCache.store(structureHashA, serializedA,
                    planA.getSlots().length, planA.getExternalInputKeys().length,
                    planA.getRequestedOutputs().size(), "out");
            DspPlanDiskCache.storeModelIdentityIndex(
                    planA.getRequestedOutputs(), planA.getExternalInputKeys(), planA.getSlots(), structureHashA);

            DspPlanDiskCache.store(structureHashB, serializedB,
                    planB.getSlots().length, planB.getExternalInputKeys().length,
                    planB.getRequestedOutputs().size(), "out");
            DspPlanDiskCache.storeModelIdentityIndex(
                    planB.getRequestedOutputs(), planB.getExternalInputKeys(), planB.getSlots(), structureHashB);

            // Before the fix, both stores above hit the SAME dsp_model_<hash>.idx file
            // (the collision), so looking the index up "by A's metadata" and "by B's
            // metadata" was literally the same lookup — one of the two loads below was
            // guaranteed to come back with the wrong graph's bytes.
            byte[] loadedForA = DspPlanDiskCache.tryLoadByModelIdentity(
                    planA.getRequestedOutputs(), planA.getExternalInputKeys(), planA.getSlots());
            byte[] loadedForB = DspPlanDiskCache.tryLoadByModelIdentity(
                    planB.getRequestedOutputs(), planB.getExternalInputKeys(), planB.getSlots());

            assertArrayEquals(serializedA, loadedForA,
                    "model-identity lookup for graph A's metadata must return graph A's own bytes, not "
                            + "graph B's — a mismatch here reproduces the reported STALE-churn bug");
            assertArrayEquals(serializedB, loadedForB,
                    "model-identity lookup for graph B's metadata must return graph B's own bytes, not "
                            + "graph A's — a mismatch here reproduces the reported STALE-churn bug");
        } finally {
            if (prevDir == null) {
                System.clearProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_DIR);
            } else {
                System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_DIR, prevDir);
            }
        }
    }
}
