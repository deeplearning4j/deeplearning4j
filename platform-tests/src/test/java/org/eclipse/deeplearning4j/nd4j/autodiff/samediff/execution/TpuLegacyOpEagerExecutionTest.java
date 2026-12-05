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

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff.execution;

import org.eclipse.deeplearning4j.nd4j.backends.RegisteredBackends;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BroadcastOp;
import org.nd4j.linalg.api.ops.IndexAccumulation;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.RandomOp;
import org.nd4j.linalg.api.ops.ReduceOp;
import org.nd4j.linalg.api.ops.ScalarOp;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAddOp;
import org.nd4j.linalg.api.ops.impl.indexaccum.FirstIndex;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.CopyOp;
import org.nd4j.linalg.api.ops.impl.transforms.same.Abs;
import org.nd4j.linalg.api.ops.random.impl.UniformDistribution;
import org.nd4j.linalg.api.rng.Random;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.conditions.Conditions;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Exercises TPU eager (non-DSP-plan) dispatch of legacy numbered ops --
 * {@code Op}, {@code Op+OpContext}, {@code ScalarOp}, {@code ReduceOp}, {@code Variance},
 * {@code IndexAccumulation}, {@code BroadcastOp} and {@code RandomOp}. They travel through the
 * standard legacy exec* JNI entries every backend uses. The TPU build implements those entries in
 * legacy/tpu/NativeOps_execution.cpp, which runs each (family, opNum) tuple through
 * TpuEagerExecutor::executeLegacy: the shared KernelSpec/StableHLO/PJRT path every custom op
 * already takes on TPU. Each positive case targets a (family, opNum) tuple this module's own static
 * KernelSpec coverage audit confirmed has a row (so the TPU result is expected to be produced, not
 * merely admitted) and asserts against a closed-form reference computed in plain Java -- the same
 * numeric contract {@code NativeOpExecutioner} (the CPU oracle) computes for these op classes.
 *
 * <p>The last case targets a tuple the SAME audit confirmed has NO row --
 * {@code LEGACY_PAIRWISE_TRANSFORM}/{@code CopyPws} (opNum 1) -- and asserts admission declines
 * with {@code KernelSpecRegistry::findLegacyRejectionReason}'s own tuple-specific reason, never a
 * generic message.</p>
 */
@Tag(TagNames.TPU)
public class TpuLegacyOpEagerExecutionTest {

    private static void assumeTpuBackendActive() {
        Nd4jBackend backend = RegisteredBackends.require("org.nd4j.linalg.jtpu.JTpuBackend",
                "nd4j-tpu is not on the classpath; run from platform-tests with -Ptest-tpu");
        assumeTrue(backend.canRun(), "No addressable TPU PJRT device is available");
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.TPU,
                "Nd4j's active executioner is not TPU; run with -Dbackend.artifactId=nd4j-tpu");
    }

    // ── Op: LEGACY_TRANSFORM_SAME / Abs (opNum 0) -- covered ──

    @Test
    public void plainOpAbsDispatchesAndMatchesClosedForm() {
        assumeTpuBackendActive();
        INDArray x = Nd4j.create(new double[]{-1, -2, 3, -4});
        Op op = new Abs(x);
        INDArray z = Nd4j.getExecutioner().exec(op);
        assertNotNull(z);
        assertEquals(1.0, z.getDouble(0));
        assertEquals(2.0, z.getDouble(1));
        assertEquals(3.0, z.getDouble(2));
        assertEquals(4.0, z.getDouble(3));
    }

    // ── Op + OpContext: same (family, opNum) as above, through the OpContext overload ──

    @Test
    public void plainOpAbsViaOpContextDispatchesAndMatchesClosedForm() throws Exception {
        assumeTpuBackendActive();
        INDArray x = Nd4j.create(new double[]{-5, 6, -7, 8});
        Op op = new Abs(x);
        INDArray z = Nd4j.createUninitialized(x.dataType(), x.shape());
        try (OpContext context = Nd4j.getExecutioner().buildContext()) {
            context.setInputArray(0, x);
            context.setOutputArray(0, z);
            INDArray result = Nd4j.getExecutioner().exec(op, context);
            assertNotNull(result);
            assertEquals(5.0, result.getDouble(0));
            assertEquals(6.0, result.getDouble(1));
            assertEquals(7.0, result.getDouble(2));
            assertEquals(8.0, result.getDouble(3));
        }
    }

    // ── ScalarOp: LEGACY_SCALAR / Add (opNum 0) -- covered ──

    @Test
    public void scalarAddDispatchesAndMatchesClosedForm() {
        assumeTpuBackendActive();
        INDArray x = Nd4j.create(new double[]{1, 2, 3, 4});
        ScalarOp op = new ScalarAdd(x, 5.0);
        INDArray z = Nd4j.getExecutioner().exec(op);
        assertNotNull(z);
        assertEquals(6.0, z.getDouble(0));
        assertEquals(7.0, z.getDouble(1));
        assertEquals(8.0, z.getDouble(2));
        assertEquals(9.0, z.getDouble(3));
    }

    // ── ReduceOp: LEGACY_REDUCE_SAME / Sum (opNum 0) -- covered ──

    @Test
    public void reduceSumDispatchesAndMatchesClosedForm() {
        assumeTpuBackendActive();
        INDArray x = Nd4j.create(new double[]{1, 2, 3, 4, 5, 6}, new long[]{2, 3});
        ReduceOp op = new Sum(x);
        INDArray z = Nd4j.getExecutioner().exec(op);
        assertNotNull(z);
        assertEquals(21.0, z.getDouble(0),
                "sum of all elements must be computed by the TPU dispatch, not a stand-in");
    }

    // ── Variance: LEGACY_STATS / SummaryStatsVariance (opNum 0) -- covered ──

    @Test
    public void varianceDispatchesAndMatchesClosedForm() {
        assumeTpuBackendActive();
        INDArray x = Nd4j.create(new double[]{1, 2, 3, 4});
        Variance op = new Variance(x, false);
        INDArray z = Nd4j.getExecutioner().exec(op);
        assertNotNull(z);
        // Population variance (biasCorrected=false): mean=2.5, mean((x-mean)^2) = 5.0/4 = 1.25.
        assertEquals(1.25, z.getDouble(0));
    }

    // ── IndexAccumulation: LEGACY_INDEX_REDUCE / FirstIndex (opNum 4) -- covered ──

    @Test
    public void indexAccumulationFirstIndexDispatchesAndMatchesClosedForm() {
        assumeTpuBackendActive();
        INDArray x = Nd4j.create(new double[]{1, 2, 3, 4});
        IndexAccumulation op = new FirstIndex(x, Conditions.greaterThan(2.0));
        INDArray z = Nd4j.getExecutioner().exec(op);
        assertNotNull(z);
        // First (C-order) position whose element is > 2.0 is index 2 (value 3).
        assertEquals(2L, z.getLong(0));
    }

    // ── BroadcastOp: LEGACY_BROADCAST / Add (opNum 0) -- covered ──

    @Test
    public void broadcastAddDispatchesAndMatchesClosedForm() {
        assumeTpuBackendActive();
        INDArray x = Nd4j.create(new double[]{1, 2, 3, 4});
        INDArray y = Nd4j.create(new double[]{10, 20, 30, 40});
        INDArray z = Nd4j.createUninitialized(x.dataType(), x.shape());
        BroadcastOp op = new BroadcastAddOp(x, y, z, 0);
        INDArray result = Nd4j.getExecutioner().exec(op);
        assertNotNull(result);
        assertEquals(11.0, result.getDouble(0));
        assertEquals(22.0, result.getDouble(1));
        assertEquals(33.0, result.getDouble(2));
        assertEquals(44.0, result.getDouble(3));
    }

    // ── RandomOp: LEGACY_RANDOM / UniformDistribution (opNum 0) -- covered; also exercises the
    //    RNG state round trip (root/node state must advance, proving a real native draw ran). ──

    @Test
    public void randomUniformDispatchesAndAdvancesRngState() {
        assumeTpuBackendActive();
        Random random = Nd4j.getRandom();
        long rootBefore = random.rootState();
        long nodeBefore = random.nodeState();

        RandomOp op = new UniformDistribution(0.0, 1.0, DataType.FLOAT, 4);
        INDArray z = Nd4j.getExecutioner().exec(op, random);
        assertNotNull(z);
        for (int i = 0; i < z.length(); i++) {
            double value = z.getDouble(i);
            assertTrue(value >= 0.0 && value < 1.0,
                    "UniformDistribution(0,1) value out of range at index " + i + ": " + value);
        }

        boolean advanced = random.rootState() != rootBefore || random.nodeState() != nodeBefore;
        assertTrue(advanced, "RNG root/node state must advance after a real native draw, not stay frozen");
    }

    // ── Decline path: LEGACY_PAIRWISE_TRANSFORM / CopyPws (opNum 1) -- this module's own static
    //    KernelSpec coverage audit confirmed NO row exists for this tuple (unlike every other tuple
    //    exercised above). Admission must decline with the resolver's own per-tuple reason
    //    (KernelSpecRegistry::findLegacyRejectionReason), never a generic message. ──

    @Test
    public void pairwiseCopyWithNoKernelSpecRowDeclinesWithResolverReason() {
        assumeTpuBackendActive();
        INDArray x = Nd4j.create(new double[]{1, 2, 3});
        INDArray y = Nd4j.create(new double[]{4, 5, 6});
        INDArray z = x.dup();
        // CopyOp(x, y, z): y != null classifies it as LEGACY_PAIRWISE_TRANSFORM (not
        // LEGACY_TRANSFORM_SAME) at opNum 1 (CopyOp.opNum()), per LegacyOpIdentity.classify.
        Op op = new CopyOp(x, y, z);

        RuntimeException thrown = assertThrows(RuntimeException.class, () -> Nd4j.getExecutioner().exec(op));
        assertTrue(thrown.getMessage().contains("has no KernelSpec row or alias registered"),
                "decline must carry findLegacyRejectionReason's own tuple-specific reason, not a"
                        + " generic message. Actual message: " + thrown.getMessage());
    }
}
