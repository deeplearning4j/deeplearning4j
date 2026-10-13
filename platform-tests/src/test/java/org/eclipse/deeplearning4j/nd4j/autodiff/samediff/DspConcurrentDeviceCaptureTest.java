/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.PrintWriter;
import java.io.StringWriter;
import java.util.HashMap;
import java.util.Map;
import java.util.Queue;
import java.util.Random;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * One SameDiff executed at the same time from threads bound to different CUDA devices.
 *
 * <p>Every thread owns its DSP plan, but the graph variable lives on the device the graph was
 * built on. The other device's plan reads it through a cross-device replica on every execution
 * while the home device's first executions capture a CUDA graph. The capture must survive the
 * other thread's cross-device traffic, and both devices must compute the exact product.</p>
 */
public class DspConcurrentDeviceCaptureTest extends BaseND4JTest {
    private static final int ROUNDS = 16;
    private static final int HOME_EXECUTIONS = 10;
    private static final int ROWS = 4;
    private static final int SIZE = 32;

    @Override
    public DataType getDataType() { return DataType.FLOAT; }

    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void homeCaptureSurvivesOtherDeviceReadingTheSharedVariable(int homeDevice) throws Exception {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "requires CUDA");
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() >= 2, "requires two CUDA devices");
        int otherDevice = homeDevice == 0 ? 1 : 0;
        int savedDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        ExecutorService pool = Executors.newFixedThreadPool(2);
        Queue<String> errors = new ConcurrentLinkedQueue<>();
        try {
            for (int round = 0; round < ROUNDS && errors.isEmpty(); round++) {
                Nd4j.getAffinityManager().setDeviceForCurrentThread(homeDevice);
                float[][] weights = integerMatrix(new Random(round), SIZE, SIZE);
                try (SameDiff sd = SameDiff.create()) {
                    SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, SIZE);
                    SDVariable w = sd.var("w", Nd4j.createFromArray(weights));
                    sd.mmul("out", input, w);
                    sd.enableWorkspaceMode(4 * 1024 * 1024);

                    String label = "round " + round + ", home device " + homeDevice;
                    CyclicBarrier start = new CyclicBarrier(2);
                    AtomicBoolean homeDone = new AtomicBoolean();
                    long seed = 1000L * round;
                    Future<?> home = pool.submit(() -> {
                        try {
                            execute(sd, weights, homeDevice, start, HOME_EXECUTIONS, null, seed);
                        } finally {
                            homeDone.set(true);
                        }
                        assertTrue(DspPlanAssertions.getTotalGraphReplays(sd) > 0,
                                label + ": the home device plan never replayed a captured graph");
                        DspPlanAssertions.assertNoCaptureFailures(sd, label + ", home thread");
                        return null;
                    });
                    Future<?> other = pool.submit(() -> {
                        execute(sd, weights, otherDevice, start, HOME_EXECUTIONS, homeDone, seed + 1);
                        DspPlanAssertions.assertNoCaptureFailures(sd, label + ", device " + otherDevice + " thread");
                        return null;
                    });
                    collect(home, "device " + homeDevice + " (home) " + label, errors);
                    collect(other, "device " + otherDevice + " " + label, errors);
                }
            }
        } finally {
            pool.shutdownNow();
            Nd4j.getAffinityManager().setDeviceForCurrentThread(savedDevice);
        }
        if (!errors.isEmpty()) {
            fail(errors.size() + " worker(s) failed:\n" + String.join("\n", errors));
        }
    }

    /**
     * Runs the graph on {@code device} at least {@code executions} times and, when
     * {@code until} is given, until it is set. Every result is checked against the host product.
     */
    private static void execute(SameDiff sd, float[][] weights, int device, CyclicBarrier start,
                                int executions, AtomicBoolean until, long seed) throws Exception {
        Nd4j.getAffinityManager().setDeviceForCurrentThread(device);
        start.await(1, TimeUnit.MINUTES);
        Random random = new Random(seed);
        for (int i = 0; i < executions || (until != null && !until.get()); i++) {
            float[][] in = integerMatrix(random, ROWS, SIZE);
            try (INDArray input = Nd4j.createFromArray(in)) {
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("input", input);
                Map<String, INDArray> result = sd.output(feeds, "out");
                try {
                    INDArray out = result.get("out");
                    assertArrayEquals(new long[] {ROWS, SIZE}, out.shape(),
                            "device " + device + " execution " + i + " shape");
                    assertArrayEquals(product(in, weights), out.data().asFloat(), 0f,
                            "device " + device + " execution " + i + " values");
                } finally {
                    result.values().forEach(INDArray::close);
                }
            }
        }
    }

    private static void collect(Future<?> worker, String label, Queue<String> errors) throws InterruptedException {
        try {
            worker.get(5, TimeUnit.MINUTES);
        } catch (ExecutionException e) {
            StringWriter trace = new StringWriter();
            e.getCause().printStackTrace(new PrintWriter(trace));
            errors.add(label + ": " + trace);
        } catch (TimeoutException e) {
            worker.cancel(true);
            errors.add(label + ": did not finish within 5 minutes");
        }
    }

    /** Small integers keep every product and sum exact in FP32 and TF32. */
    private static float[][] integerMatrix(Random random, int rows, int columns) {
        float[][] matrix = new float[rows][columns];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < columns; c++) {
                matrix[r][c] = random.nextInt(5) - 2;
            }
        }
        return matrix;
    }

    private static float[] product(float[][] a, float[][] b) {
        int columns = b[0].length;
        float[] result = new float[a.length * columns];
        for (int r = 0; r < a.length; r++) {
            for (int c = 0; c < columns; c++) {
                float sum = 0f;
                for (int k = 0; k < b.length; k++) {
                    sum += a[r][k] * b[k][c];
                }
                result[r * columns + c] = sum;
            }
        }
        return result;
    }
}
