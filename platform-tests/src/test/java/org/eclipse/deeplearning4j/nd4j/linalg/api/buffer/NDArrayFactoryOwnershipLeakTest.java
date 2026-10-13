/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Arrays built by libnd4j's NDArrayFactory own the DataBuffer the factory allocated for them, so an op that
 * creates and deletes factory temporaries leaves the native memory counters where they started. Also covers
 * ops that used to sort or overwrite the caller's input in place of a private copy.
 */
@NativeTag
@Isolated("Reads process-wide native memory counters")
public class NDArrayFactoryOwnershipLeakTest {
    private static final int HOST_GROUP = 0;    // memory::MemoryType::HOST
    private static final int DEVICE_GROUP = 10; // memory::MemoryType::DEVICE
    private static final int WARM_UP_CALLS = 16;
    private static final int MEASURED_CALLS = 256;
    private static final int WINDOWS = 3;

    @Test
    public void im2colReleasesItsPaddingScalar() {
        requireCpuOrCuda();
        INDArray x = Nd4j.linspace(1, 16, 16, DataType.FLOAT).reshape(1, 1, 4, 4);
        INDArray z = Nd4j.create(DataType.FLOAT, 1, 1, 2, 2, 3, 3);
        DynamicCustomOp op = DynamicCustomOp.builder("im2col")
                .addInputs(x)
                .addOutputs(z)
                .addIntegerArguments(2, 2, 1, 1, 0, 0, 1, 1, 0)
                .build();

        assertNoNativeGrowth("im2col", () -> Nd4j.exec(op));

        // z[0, 0, kh, kw, oh, ow] = x[oh + kh][ow + kw], and x[r][c] = 4r + c + 1
        assertEquals(1f, z.getFloat(0, 0, 0, 0, 0, 0), 0f);
        assertEquals(8f, z.getFloat(0, 0, 0, 1, 1, 2), 0f);
        assertEquals(16f, z.getFloat(0, 0, 1, 1, 2, 2), 0f);
    }

    @Test
    public void matrixInverseReleasesItsWorkingMatrices() {
        requireCpuOrCuda();
        INDArray x = Nd4j.createFromArray(diagonallyDominant(4));
        INDArray z = Nd4j.create(DataType.FLOAT, 4, 4);
        DynamicCustomOp op = DynamicCustomOp.builder("matrix_inverse")
                .addInputs(x)
                .addOutputs(z)
                .build();

        assertNoNativeGrowth("matrix_inverse", () -> Nd4j.exec(op));

        assertIdentity(x.mmul(z).toFloatMatrix(), "x * inverse(x)");
    }

    @Test
    public void matrixInverseLeavesItsInputUntouched() {
        requireCpuOrCuda();
        float[][][] batch = {diagonallyDominant(3), diagonallyDominant(3)};
        batch[1][0][2] = -0.75f;
        batch[1][2][0] = 0.5f;
        INDArray x = Nd4j.createFromArray(batch);
        INDArray z = Nd4j.create(DataType.FLOAT, 2, 3, 3);

        Nd4j.exec(DynamicCustomOp.builder("matrix_inverse").addInputs(x).addOutputs(z).build());
        Nd4j.getExecutioner().commit();

        for (int b = 0; b < batch.length; b++) {
            INDArray input = x.slice(b);
            for (int r = 0; r < 3; r++)
                assertArrayEquals(batch[b][r], input.getRow(r).toFloatVector(), 0f, "input matrix " + b + " row " + r);
            assertIdentity(input.mmul(z.slice(b)).toFloatMatrix(), "matrix " + b + " * its inverse");
        }
    }

    /**
     * matrix_inverse is declared in-place capable (DECLARE_OP(matrix_inverse, 1, 1, true) and
     * OP_IMPL(matrix_inverse, 1, 1, true)): the output argument may alias the input argument's
     * buffer. {@code helpers::inverse_} used to zero-fill its output before copying the input
     * into its LU working buffer, so an in-place call zeroed the (aliased) input before ever
     * reading it, turned a well-conditioned matrix into the zero matrix, and tripped the
     * near-singular check inside the LU decomposition. Before the fix this threw a
     * RuntimeException ("Native execution exec failed ... has no inverse due determinant is
     * 0.000000") instead of computing the inverse.
     */
    @Test
    public void matrixInverseInPlaceMatchesOutOfPlace() {
        requireCpuOrCuda();
        float[][] values = diagonallyDominant(4);

        INDArray outOfPlaceInput = Nd4j.createFromArray(values);
        INDArray outOfPlaceOutput = Nd4j.create(DataType.FLOAT, 4, 4);
        Nd4j.exec(DynamicCustomOp.builder("matrix_inverse")
                .addInputs(outOfPlaceInput)
                .addOutputs(outOfPlaceOutput)
                .build());
        Nd4j.getExecutioner().commit();

        // Same input data, but output aliases input: true in-place execution.
        INDArray inPlace = Nd4j.createFromArray(values);
        Nd4j.exec(DynamicCustomOp.builder("matrix_inverse")
                .addInputs(inPlace)
                .addOutputs(inPlace)
                .build());
        Nd4j.getExecutioner().commit();

        assertArrayEquals(outOfPlaceOutput.toFloatVector(), inPlace.toFloatVector(), 1e-5f,
                "in-place matrix_inverse must match the out-of-place result");
        assertIdentity(Nd4j.createFromArray(values).mmul(inPlace).toFloatMatrix(),
                "x * in-place-inverse(x)");
    }

    /** Batched (rank 3) counterpart of {@link #matrixInverseInPlaceMatchesOutOfPlace()}. */
    @Test
    public void matrixInverseInPlaceMatchesOutOfPlaceBatched() {
        requireCpuOrCuda();
        float[][][] batch = {diagonallyDominant(3), diagonallyDominant(3)};
        batch[1][0][2] = -0.75f;
        batch[1][2][0] = 0.5f;

        INDArray outOfPlaceOutput = Nd4j.create(DataType.FLOAT, 2, 3, 3);
        Nd4j.exec(DynamicCustomOp.builder("matrix_inverse")
                .addInputs(Nd4j.createFromArray(batch))
                .addOutputs(outOfPlaceOutput)
                .build());
        Nd4j.getExecutioner().commit();

        INDArray inPlace = Nd4j.createFromArray(batch);
        Nd4j.exec(DynamicCustomOp.builder("matrix_inverse")
                .addInputs(inPlace)
                .addOutputs(inPlace)
                .build());
        Nd4j.getExecutioner().commit();

        assertArrayEquals(outOfPlaceOutput.toFloatVector(), inPlace.toFloatVector(), 1e-5f,
                "batched in-place matrix_inverse must match the out-of-place result");
    }

    @Test
    public void nthElementOfEachRowLeavesTheInputUnsorted() {
        requireCpuOrCuda();
        float[][] rows = {{4, 1, 3, 2}, {9, 7, 8, 6}, {-1, -3, -2, 0}};
        INDArray input = Nd4j.createFromArray(rows);

        INDArray ascending = nthElement(input, 1, false, Nd4j.create(DataType.FLOAT, 3));
        assertArrayEquals(new float[]{2, 7, -2}, ascending.toFloatVector(), 0f, "second smallest of each row");
        assertUnchanged(rows, input);

        INDArray descending = nthElement(input, 1, true, Nd4j.create(DataType.FLOAT, 3));
        assertArrayEquals(new float[]{3, 8, -1}, descending.toFloatVector(), 0f, "second largest of each row");
        assertUnchanged(rows, input);
    }

    @Test
    public void nthElementOfAVectorLeavesTheInputUnsorted() {
        requireCpuOrCuda();
        float[] values = {4, 1, 3, 2};
        INDArray input = Nd4j.createFromArray(values);

        INDArray third = nthElement(input, 2, false, Nd4j.scalar(0f));
        assertEquals(3f, third.getFloat(0), 0f, "third smallest");
        assertArrayEquals(values, input.toFloatVector(), 0f, "input after nth_element");
    }

    private static INDArray nthElement(INDArray input, int n, boolean reverse, INDArray output) {
        Nd4j.exec(DynamicCustomOp.builder("nth_element")
                .addInputs(input, Nd4j.scalar(n))
                .addOutputs(output)
                .addIntegerArguments(reverse ? 1 : 0)
                .build());
        Nd4j.getExecutioner().commit();
        return output;
    }

    private static void assertUnchanged(float[][] expected, INDArray actual) {
        float[][] values = actual.toFloatMatrix();
        for (int r = 0; r < expected.length; r++)
            assertArrayEquals(expected[r], values[r], 0f, "input row " + r + " after nth_element");
    }

    /** Well conditioned, so a float inverse multiplies back to the identity within 1e-5. */
    private static float[][] diagonallyDominant(int size) {
        float[][] matrix = new float[size][size];
        for (int r = 0; r < size; r++)
            for (int c = 0; c < size; c++)
                matrix[r][c] = r == c ? 5f + r : 1f / (2 + r + c);
        return matrix;
    }

    private static void assertIdentity(float[][] product, String what) {
        for (int r = 0; r < product.length; r++)
            for (int c = 0; c < product[r].length; c++)
                assertEquals(r == c ? 1f : 0f, product[r][c], 1e-5f, what + " at [" + r + ", " + c + "]");
    }

    /**
     * Runs the call until lazy caches are populated, then requires a window of calls that moves neither the HOST
     * nor the DEVICE group counter. Any growth fails at once. A window that shrinks means memory released outside
     * the call (for example a collected array from an earlier test) landed inside it, so the window is retried.
     */
    private static void assertNoNativeGrowth(String what, Runnable call) {
        Environment env = Nd4j.getEnvironment();
        for (int i = 0; i < WARM_UP_CALLS; i++)
            call.run();
        Nd4j.getExecutioner().commit();

        StringBuilder shrunk = new StringBuilder();
        for (int window = 0; window < WINDOWS; window++) {
            long host = env.getGroupCounter(HOST_GROUP);
            long device = env.getGroupCounter(DEVICE_GROUP);
            for (int i = 0; i < MEASURED_CALLS; i++)
                call.run();
            Nd4j.getExecutioner().commit();
            long hostDelta = env.getGroupCounter(HOST_GROUP) - host;
            long deviceDelta = env.getGroupCounter(DEVICE_GROUP) - device;

            assertFalse(hostDelta > 0 || deviceDelta > 0, String.format(
                    "%s kept native memory: HOST +%d bytes, DEVICE +%d bytes over %d calls (%.1f / %.1f bytes per call)",
                    what, hostDelta, deviceDelta, MEASURED_CALLS,
                    hostDelta / (double) MEASURED_CALLS, deviceDelta / (double) MEASURED_CALLS));
            if (hostDelta == 0 && deviceDelta == 0)
                return;
            shrunk.append(String.format(" [HOST %d, DEVICE %d]", hostDelta, deviceDelta));
        }
        fail(what + ": every measured window shrank, so none isolated the op:" + shrunk);
    }

    private static boolean isBackend(String name) {
        return name.equalsIgnoreCase(Nd4j.getExecutioner().getEnvironmentInformation().getProperty("backend"));
    }

    /**
     * The counter expectations follow the CPU and CUDA allocation conventions, and the copy-before-sort fixes live in
     * the CPU and CUDA helpers. Vulkan has no matrix_inverse or nth_element kernel and rejects both ops.
     */
    private static void requireCpuOrCuda() {
        assumeTrue(isBackend("CUDA") || isBackend("CPU"), "CPU or CUDA backend");
    }
}
