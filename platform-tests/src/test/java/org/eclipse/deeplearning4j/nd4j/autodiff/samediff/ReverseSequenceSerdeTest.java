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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ReverseSequence;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * reverse_sequence differentiates after a FlatBuffers round trip. A restored op gets its integer arguments back but not
 * its seqDim and batchDim fields, and its gradient is another reverse_sequence built from those fields, so the op must
 * restore them from the arguments: seqDim from the first, batchDim from the second, or 0 (native's default) when the
 * call omits it.
 * <p>
 * Each graph is serialized before any gradient is built, so the restored graph differentiates its own deserialized op.
 * Every case uses a (seqDim, batchDim) pair other than (0, 0), the pair an unrestored op falls back to. reverse_sequence
 * permutes positions and is its own inverse, so the gradient of sum(w * reverse_sequence(x)) is reverse_sequence(w),
 * exactly in every type.
 */
@Tag(TagNames.SAMEDIFF)
@NativeTag
public class ReverseSequenceSerdeTest extends BaseNd4jTestWithBackends {

    private static final long[] SHAPE = {2, 3, 4};
    private static final DataType[] TYPES = {DataType.HALF, DataType.FLOAT, DataType.DOUBLE};
    /** (seqDim, batchDim) pairs. */
    private static final int[][] DIMS = {{2, 1}, {0, 2}, {1, 0}};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gradAfterRoundTrip(Nd4jBackend backend) throws IOException {
        List<String> failures = new ArrayList<>();
        for (DataType type : TYPES) {
            for (int[] dims : DIMS) check(failures, type, dims[0], dims[1], true);
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    /** The call with seqDim alone: batchDim is 0, before and after the round trip. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gradAfterRoundTripWithoutBatchDim(Nd4jBackend backend) throws IOException {
        List<String> failures = new ArrayList<>();
        for (DataType type : TYPES) {
            for (int seqDim : new int[]{1, 2}) check(failures, type, seqDim, 0, false);
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    /**
     * @param withBatchDim whether the op carries batchDim as its second integer argument; without it the op has seqDim
     *                     alone and batchDim must be 0
     */
    private static void check(List<String> failures, DataType type, int seqDim, int batchDim, boolean withBatchDim)
            throws IOException {
        String label = type + " seqDim " + seqDim + (withBatchDim ? " batchDim " + batchDim : " (batchDim omitted)");
        int length = (int) (SHAPE[0] * SHAPE[1] * SHAPE[2]);
        INDArray xArr = Nd4j.createFromArray(values(length, 1)).reshape('c', SHAPE).castTo(type);
        INDArray wArr = Nd4j.createFromArray(values(length, 4)).reshape('c', SHAPE).castTo(type);
        INDArray lengths = Nd4j.createFromArray(sequenceLengths(seqDim, batchDim));

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", xArr);
        SDVariable seqLengths = sd.constant("lengths", lengths);
        ReverseSequence op = new ReverseSequence(sd, x, seqLengths, seqDim, batchDim);
        if (!withBatchDim) {
            op.clearIArguments();
            op.addIArgument(seqDim);
        }
        SDVariable loss = op.outputVariable().mul(sd.constant("w", wArr)).sum();
        loss.markAsLoss();

        SameDiff restored = SameDiff.fromFlatBuffers(sd.asFlatBuffers(false));
        long[] restoredArgs = restoredOp(restored).iArgs();
        long[] expectedArgs = withBatchDim ? new long[]{seqDim, batchDim} : new long[]{seqDim};
        if (!Arrays.equals(expectedArgs, restoredArgs)) {
            failures.add(label + ": restored integer arguments " + Arrays.toString(restoredArgs) + ", expected "
                    + Arrays.toString(expectedArgs));
        }

        INDArray expected = Nd4j.exec(new ReverseSequence(wArr, lengths, seqDim, batchDim))[0];
        Map<String, INDArray> before = sd.calculateGradients(null, "x");
        compareExactly(failures, label + " dL/dx before the round trip", expected, before.get("x"));
        Map<String, INDArray> after = restored.calculateGradients(null, "x");
        compareExactly(failures, label + " dL/dx after the round trip", expected, after.get("x"));

        if (type == DataType.DOUBLE && !GradCheckUtil.checkGradients(restored, null)) {
            failures.add(label + ": numerical gradient check of the restored graph failed");
        }
    }

    private static ReverseSequence restoredOp(SameDiff restored) {
        for (DifferentialFunction function : restored.ops()) {
            if (function instanceof ReverseSequence) return (ReverseSequence) function;
        }
        throw new IllegalStateException("the restored graph has no reverse_sequence op");
    }

    /** One length per batch entry, from the full sequence down: full and partial reversals, and length 1 (none). */
    private static int[] sequenceLengths(int seqDim, int batchDim) {
        int batch = (int) SHAPE[batchDim];
        int sequence = (int) SHAPE[seqDim];
        int[] lengths = new int[batch];
        for (int i = 0; i < batch; i++) lengths[i] = sequence - (i % sequence);
        return lengths;
    }

    /** Neither zero nor repeating quickly: |value| in [0.4, 1.6], alternating in sign. */
    private static double[] values(int count, int seed) {
        double[] values = new double[count];
        for (int i = 0; i < count; i++) {
            double magnitude = 0.4 + ((i * 7 + seed * 13) % 13) / 10.0;
            values[i] = (i + seed) % 2 == 0 ? magnitude : -magnitude;
        }
        return values;
    }

    private static void compareExactly(List<String> failures, String what, INDArray expected, INDArray actual) {
        if (actual == null) {
            failures.add(what + ": no gradient");
            return;
        }
        double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        if (!Arrays.equals(e, a)) {
            int first = 0;
            while (first < Math.min(e.length, a.length) && e[first] == a[first]) first++;
            failures.add(what + ": differs (lengths " + e.length + "/" + a.length + "), first at " + first);
        }
    }
}
