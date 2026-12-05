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

package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Random;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Measured repeat-run determinism of a split-K-regime GEMM on the ZLUDA artifact (ADR-0087, ADR-0102's
 * ZLUDA tier, ADR-0184 §5). zluda_amd's contraction order is VENDOR (ContractionUlpBounds.h) — this test is
 * the repeat-run measurement, not an assumed-deterministic claim:
 *
 * <p>libnd4j's ZLUDA path sets ROCBLAS_DEFAULT_ATOMICS_MODE=0 before its first cublasCreate
 * (ZludaRuntime.h configureRocblasAtomicsDefault — the documented per-process route, because ZLUDA's
 * cublasSetAtomicsMode is the NOT_SUPPORTED stub), so where the bundled rocBLAS honours the variable
 * (6.2-equivalent or newer) the handles are atomics-not-allowed and a repeat run is expected to be
 * bit-identical. This test measures exactly that and states the outcome in its failure message: a
 * differing run names the declaration to measure through ContractionUlpMeasurementTest rather than
 * quietly passing on an unmeasured artifact.
 *
 * <p>Selected explicitly by {@code -Ptest-zluda} (groups zluda,rocm,amd-gpu), as {@link ZludaSmokeTest}
 * is; it reads Nd4j directly through the loaded ZLUDA backend.
 */
@Slf4j
@Tag(TagNames.ZLUDA)
@Tag(TagNames.ROCM)
@Tag(TagNames.AMD_GPU)
@DisplayName("Measured repeat-run determinism of a split-K GEMM on ZLUDA")
public class ZludaMatmulAtomicsDeterminismTest {

    /**
     * A GEMM whose K spans several split-K chunks (the regime where atomics change the bits), repeated
     * three times: every run must produce the identical bits.
     */
    @Test
    @DisplayName("A split-K-shaped GEMM repeats bit for bit")
    public void splitKGemmRepeatsBitForBit() {
        final Random rng = new Random(0x5A7DA);
        final int m = 8, k = 8192, n = 2048;
        // Mid-binade operands (as the CUDA determinism test uses): the products stay exact in FP16's
        // range while the K fold is long enough to split
        final INDArray x = midBinade(DataType.HALF, m, k, rng);
        final INDArray y = midBinade(DataType.HALF, k, n, rng);

        final Set<String> distinct = new HashSet<>();
        final int runs = 3;
        final INDArray[] outputs = new INDArray[runs];
        for (int i = 0; i < runs; i++) {
            outputs[i] = Nd4j.matmul(x, y);
            distinct.add(Arrays.toString(outputs[i].castTo(DataType.DOUBLE).dup('c').data().asDouble()));
        }
        log.info("ZLUDA split-K determinism: {} runs over [{}x{}]x[{}x{}], {} distinct bit patterns",
                runs, m, k, k, n, distinct.size());
        assertTrue(distinct.size() == 1,
                "the ZLUDA GEMM produced " + distinct.size() + " distinct bit patterns over " + runs
                        + " repeat runs at [" + m + "x" + k + "]x[" + k + "x" + n + "] — the contraction "
                        + "ULP table's zluda_amd row must be MEASURED as non-deterministic through "
                        + "ContractionUlpMeasurementTest (never assumed deterministic); the observed "
                        + "patterns are recorded above");
    }

    private static INDArray midBinade(DataType dtype, int rows, int cols, Random rng) {
        final float[] values = new float[rows * cols];
        for (int i = 0; i < values.length; i++) values[i] = 0.5f + rng.nextFloat();
        return Nd4j.createFromArray(values).reshape(rows, cols).castTo(dtype);
    }
}
