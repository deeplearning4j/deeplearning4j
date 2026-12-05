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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.dtype.Cast;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;

/**
 * Native CPU float-&gt;integer CAST (types/saturating_cast.h, sd::sd_cast) must stay within
 * {@link #MAX_RATIO} of an integer-&gt;integer CAST that reads and writes exactly the same bytes
 * (same widths, plain wrap/extend, no clamp). Both run the same cast op into a preallocated
 * output, so the timed region holds only the conversion loop; a larger ratio means the
 * saturating clamp failed to vectorize. CPU/native backend only, helpers off.
 */
class CastRulePerfGateTest {

    private static final long N = 16_000_000L;
    private static final int WARMUP_ITERATIONS = 10;
    private static final int TIMED_ITERATIONS = 30;
    private static final double MAX_RATIO = 1.25;

    private static final DataType[] SOURCES = {
            DataType.FLOAT, DataType.FLOAT, DataType.FLOAT, DataType.DOUBLE, DataType.FLOAT,
            DataType.HALF, DataType.BFLOAT16
    };
    private static final DataType[] DESTS = {
            DataType.INT32, DataType.INT8, DataType.UINT8, DataType.INT64, DataType.UINT64,
            DataType.INT16, DataType.INT32
    };
    // Integer source of the same width as SOURCES[p]; casting it to DESTS[p] moves the same bytes.
    private static final DataType[] BASELINE_SOURCES = {
            DataType.UINT32, DataType.INT32, DataType.INT32, DataType.UINT64, DataType.INT32,
            DataType.UINT16, DataType.INT16
    };

    @Test
    void castThroughputPairs() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        Assumptions.assumeTrue(backendName.contains("cpu") || backendName.contains("native"),
                "this gate measures the native CPU cast path");

        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        env.allowHelpers(false);
        try {
            for (int p = 0; p < SOURCES.length; p++) {
                DataType source = SOURCES[p];
                DataType dest = DESTS[p];

                try (INDArray source64 = Nd4j.rand(DataType.DOUBLE, N).subi(0.5).muli(2.0e9);
                     INDArray x = source64.castTo(source);
                     INDArray baselineX = source64.castTo(BASELINE_SOURCES[p]);
                     INDArray z = Nd4j.create(dest, N);
                     INDArray baselineZ = Nd4j.create(dest, N)) {

                    for (int i = 0; i < WARMUP_ITERATIONS; i++) {
                        castInto(x, z);
                        castInto(baselineX, baselineZ);
                    }

                    double[] castMs = new double[TIMED_ITERATIONS];
                    double[] baseMs = new double[TIMED_ITERATIONS];
                    for (int i = 0; i < TIMED_ITERATIONS; i++) {
                        long t0 = System.nanoTime();
                        castInto(x, z);
                        castMs[i] = (System.nanoTime() - t0) / 1.0e6;

                        long t1 = System.nanoTime();
                        castInto(baselineX, baselineZ);
                        baseMs[i] = (System.nanoTime() - t1) / 1.0e6;
                    }

                    Arrays.sort(castMs);
                    Arrays.sort(baseMs);
                    double castMedian = castMs[TIMED_ITERATIONS / 2];
                    double baseMedian = baseMs[TIMED_ITERATIONS / 2];
                    double ratio = castMedian / baseMedian;

                    System.out.println("CastRulePerfGateTest " + source + "->" + dest
                            + " castMedianMs=" + castMedian + " baseline " + BASELINE_SOURCES[p] + "->" + dest
                            + " medianMs=" + baseMedian + " ratio=" + ratio);

                    Assertions.assertTrue(ratio <= MAX_RATIO,
                            source + "->" + dest + " cast is " + ratio + "x the same-bytes "
                                    + BASELINE_SOURCES[p] + "->" + dest + " cast (limit " + MAX_RATIO
                                    + "x) -- the clamp did not vectorize");
                }
            }
        } finally {
            env.allowHelpers(helpersWereAllowed);
        }
    }

    /** The cast op castTo() runs, writing into a preallocated output. */
    private static void castInto(INDArray in, INDArray out) {
        Cast cast = new Cast();
        cast.addDArgument(out.dataType());
        cast.addInputArgument(in);
        cast.addOutputArgument(out);
        Nd4j.getExecutioner().exec(cast);
        Nd4j.getExecutioner().commit();
    }
}
