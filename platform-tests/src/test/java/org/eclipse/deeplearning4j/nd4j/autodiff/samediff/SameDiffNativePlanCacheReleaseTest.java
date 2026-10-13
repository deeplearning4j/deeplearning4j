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
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.learning.config.Sgd;
import org.nd4j.nativeblas.NativeOps;

import java.util.Collections;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Every executed SameDiff owns a native plan cache whose plans each hold a device-resident
 * cuBLAS capture workspace ({@code dspCublasWorkspaceMb}, 256 MB by default). Those plans
 * must be torn down when the SameDiff is closed AND when it is dropped without close():
 * FlatBufferSerdeTest dropped ~60 executed SameDiffs and filled a 24 GB device until
 * {@code CudaMemoryPool::allocateDirect} failed.
 *
 * <p>Both tests require device free memory to return to near its baseline and no
 * persistent-allocation or cuBLAS-workspace allocation failure to have been recorded.</p>
 */
@Slf4j
@Tag(TagNames.SAMEDIFF)
@NativeTag
public class SameDiffNativePlanCacheReleaseTest extends BaseNd4jTestWithBackends {

    /** Executed graphs per test; leaking them would hold GRAPHS workspaces on the device. */
    private static final int GRAPHS = 12;
    private static final int RECLAIM_ATTEMPTS = 20;

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDroppedSameDiffsReleaseNativePlans(Nd4jBackend backend) throws Exception {
        runAndCheck(false);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testClosedSameDiffsReleaseNativePlans(Nd4jBackend backend) throws Exception {
        runAndCheck(true);
    }

    private void runAndCheck(boolean close) throws Exception {
        NativeOps ops = Nd4j.getNativeOps();
        int device = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        long workspaceBytes = (long) Nd4j.getEnvironment().dspCublasWorkspaceMb() * 1024L * 1024L;

        // Warm up handles, pools and kernels once, so the baseline excludes one-time state.
        executeInference(true);
        executeTraining(true);
        long baseline = reclaim(ops, device, Long.MAX_VALUE, 1);
        long directFailuresBefore = ops.getDirectAllocationFailureCount(device);
        long workspaceFailuresBefore = ops.getCublasWorkspaceAllocationFailureCount(device);

        for (int i = 0; i < GRAPHS; i++) {
            executeInference(close);
        }
        for (int i = 0; i < GRAPHS / 2; i++) {
            executeTraining(close);
        }

        // Leaking the executed graphs keeps at least GRAPHS workspaces resident.
        long tolerance = Math.max(2 * workspaceBytes, 256L * 1024L * 1024L);
        long target = baseline - tolerance;
        long free = reclaim(ops, device, target, RECLAIM_ATTEMPTS);
        log.info("device {} free: baseline={} MB after={} MB tolerance={} MB close={}",
                device, baseline >> 20, free >> 20, tolerance >> 20, close);

        assertEquals(directFailuresBefore, ops.getDirectAllocationFailureCount(device),
                "CudaMemoryPool::allocateDirect failed while executing the graphs");
        assertEquals(workspaceFailuresBefore, ops.getCublasWorkspaceAllocationFailureCount(device),
                "a per-plan cuBLAS workspace allocation failed while executing the graphs");
        assertTrue(free >= target,
                "device " + device + " free memory did not return to baseline after the SameDiffs were "
                        + (close ? "closed" : "dropped") + ": baseline=" + (baseline >> 20) + " MB, now="
                        + (free >> 20) + " MB, tolerance=" + (tolerance >> 20) + " MB");
    }

    /** Collect, release collected owners, trim the pool, and read device free memory. */
    private static long reclaim(NativeOps ops, int device, long target, int attempts) throws InterruptedException {
        long free = 0;
        for (int attempt = 0; attempt < attempts; attempt++) {
            System.gc();
            Nd4j.getDeallocatorService().flushCollectedReferences();
            ops.trimMemoryPool(device);
            free = ops.getDeviceFreeMemory(device);
            if (free >= target) break;
            Thread.sleep(100);
        }
        return free;
    }

    private static void executeInference(boolean close) {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("in", DataType.FLOAT, -1, 64);
        SDVariable w = sd.var("w", Nd4j.rand(DataType.FLOAT, 64, 32));
        SDVariable b = sd.var("b", Nd4j.rand(DataType.FLOAT, 1, 32));
        SDVariable out = sd.math().tanh("out", in.mmul(w).add(b));
        INDArray input = Nd4j.rand(DataType.FLOAT, 8, 64);
        for (int i = 0; i < 3; i++) {
            sd.output(Collections.singletonMap("in", input), out.name());
        }
        if (close) sd.close();
    }

    private static void executeTraining(boolean close) {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("in", DataType.DOUBLE, -1, 4);
        SDVariable label = sd.placeHolder("label", DataType.DOUBLE, -1, 3);
        SDVariable w = sd.var("w", Nd4j.rand(DataType.DOUBLE, 4, 3));
        SDVariable b = sd.var("b", Nd4j.rand(DataType.DOUBLE, 1, 3));
        SDVariable softmax = sd.nn().softmax(in.mmul(w).add(b), 0);
        sd.loss().meanSquaredError("loss", label, softmax, null);
        sd.setTrainingConfig(TrainingConfig.builder()
                .updater(new Sgd(1e-2))
                .dataSetFeatureMapping("in")
                .dataSetLabelMapping("label")
                .build());
        DataSet ds = new DataSet(Nd4j.rand(DataType.DOUBLE, 3, 4), Nd4j.rand(DataType.DOUBLE, 3, 3));
        for (int i = 0; i < 3; i++) {
            sd.fit(ds);
        }
        if (close) sd.close();
    }
}
