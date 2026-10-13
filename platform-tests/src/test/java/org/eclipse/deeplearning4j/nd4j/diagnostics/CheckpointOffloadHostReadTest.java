/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.diagnostics;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CheckpointOffloadD2H;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Host reads of a {@code checkpoint_offload_d2h} output see exactly the offloaded values, right
 * after the op returns.
 *
 * <p>On CUDA the op enqueues an asynchronous device-to-host copy into the output's host buffer and
 * marks that host buffer current while the copy may still be in flight. The output's
 * {@code sd::DataBuffer} carries a primary-pending event recorded behind the copy: the first host
 * read waits on that one event (no device-to-host transfer of its own), a host-to-device consumer
 * (prefetch) orders its stream after it, and freeing the output first retires it. Before that
 * event existed the read could see partially copied bytes, and the CUDA executioner additionally
 * marked the output device-written, so the read copied the never-written device buffer instead.</p>
 *
 * <ul>
 *   <li>Every element read on the host equals the device-written source value, for both the typed
 *       op class and the by-name builder, over many rounds (pool memory is recycled between rounds).
 *       On CUDA the read records no device-to-host transfer: the host copy is the op's.</li>
 *   <li>Offload immediately followed by prefetch back to the device round-trips every element.</li>
 *   <li>Freeing an offloaded output before anything reads it is safe, and later rounds that reuse
 *       the memory still read exact values.</li>
 * </ul>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
@Tag(TagNames.TRAINING)
public class CheckpointOffloadHostReadTest extends BaseNd4jTestWithBackends {

    /** Elements per offload: large enough that the copy is still in flight when the host reads. */
    private static final int N = 1 << 20;
    private static final int ROUNDS = 12;

    @Override
    public char ordering() {
        return 'c';
    }

    private static boolean isCuda() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA;
    }

    /** Host-side ramp; the expected value of element i after {@code addi(shift)} is ramp[i] + shift. */
    private static float[] ramp(int n) {
        float[] values = new float[n];
        for (int i = 0; i < n; i++) {
            values[i] = (i % 4093) - 2046;
        }
        return values;
    }

    /**
     * A FLOAT vector whose current contents were written on the device (host copy stale on a
     * device backend): element i is ramp[i] + shift.
     */
    private static INDArray deviceWritten(float[] ramp, float shift) {
        INDArray a = Nd4j.create(ramp, new long[]{ramp.length}, DataType.FLOAT);
        a.addi(shift);
        return a;
    }

    private static CustomOp offloadOp(INDArray src, boolean byName) {
        if (byName) {
            return DynamicCustomOp.builder(CheckpointOffloadD2H.OP_NAME)
                    .addInputs(src)
                    .addIntegerArguments(0, 0)
                    .build();
        }
        return new CheckpointOffloadD2H(src);
    }

    private static void assertMatches(float[] ramp, float shift, float[] actual, String context) {
        assertEquals(ramp.length, actual.length, context + ": length");
        for (int i = 0; i < ramp.length; i++) {
            float expected = ramp[i] + shift;
            if (actual[i] != expected) {
                fail(context + ": element " + i + " is " + actual[i] + ", expected " + expected);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(300)
    public void testHostReadRightAfterOffloadSeesOffloadedValues(Nd4jBackend backend) {
        float[] ramp = ramp(N);
        for (int round = 0; round < ROUNDS; round++) {
            float shift = round + 1.0f;
            boolean byName = (round & 1) == 1;
            String context = "round " + round + (byName ? " (builder)" : " (typed op)");
            try (INDArray src = deviceWritten(ramp, shift)) {
                INDArray[] out = Nd4j.exec(offloadOp(src, byName));
                assertEquals(1, out.length, context);
                try (INDArray offloaded = out[0]) {
                    HostReadCounter.Snapshot before = HostReadCounter.snapshot();
                    float[] values = offloaded.toFloatVector();
                    HostReadCounter.Snapshot delta = HostReadCounter.snapshot().since(before);
                    assertMatches(ramp, shift, values, context);
                    if (isCuda()) {
                        assertEquals(0, delta.getReads(),
                                context + ": the offload output's host copy is current; reading it must wait for "
                                        + "the op's copy, not transfer the device buffer: " + delta);
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(300)
    public void testOffloadThenImmediatePrefetchRoundTrips(Nd4jBackend backend) {
        float[] ramp = ramp(N);
        for (int round = 0; round < ROUNDS; round++) {
            float shift = -round - 0.5f;
            String context = "round " + round;
            try (INDArray src = deviceWritten(ramp, shift)) {
                INDArray[] offloaded = Nd4j.exec(offloadOp(src, (round & 1) == 0));
                // No host access in between: the prefetch must order itself after the offload copy.
                INDArray[] restored = Nd4j.exec(DynamicCustomOp.builder("checkpoint_prefetch_h2d")
                        .addInputs(offloaded[0])
                        .addIntegerArguments(Nd4j.getAffinityManager().getDeviceForCurrentThread())
                        .build());
                try (INDArray host = offloaded[0]; INDArray device = restored[0]) {
                    assertMatches(ramp, shift, device.toFloatVector(), context + ": prefetched device copy");
                    assertMatches(ramp, shift, host.toFloatVector(), context + ": offloaded host copy");
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(300)
    public void testFreeingAnUnreadOffloadIsSafe(Nd4jBackend backend) {
        float[] ramp = ramp(N);
        for (int round = 0; round < ROUNDS; round++) {
            float shift = 2.0f * round;
            String context = "round " + round;
            try (INDArray src = deviceWritten(ramp, shift)) {
                // Freed while its copy may still be in flight: the free must retire the copy first.
                INDArray[] discarded = Nd4j.exec(offloadOp(src, (round & 1) == 1));
                discarded[0].close();

                INDArray[] kept = Nd4j.exec(offloadOp(src, (round & 1) == 0));
                try (INDArray offloaded = kept[0]) {
                    assertMatches(ramp, shift, offloaded.toFloatVector(), context);
                }
            }
        }
    }
}
