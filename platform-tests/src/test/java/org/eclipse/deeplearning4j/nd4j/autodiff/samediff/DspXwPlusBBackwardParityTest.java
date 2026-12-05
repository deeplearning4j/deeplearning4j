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
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusB;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusBBp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * {@code xw_plus_b_bp}'s three gradients (dLdx/dLdw via two forward-GEMM CONTRACTs, dLdb via a
 * REDUCE SUM) are two GEMMs plus a reduction, not one vendor op, so no delegation backend has a
 * row for it (ADR-0184) and an eager call executes the native op. The {@code "xw_plus_b_bp"}
 * KernelSpec row in {@code KernelSpecOpTable.cpp} is the row's sole description. No
 * graph-backend lane lowers this row (a DSP plan declines to native).
 * On every backend the op's outputs inside an AUTO plan are checked against analytic gradients
 * built from INDArray primitives. Where Triton is available it also proves the row does not
 * break DSP plan compilation: the op must still execute,
 * and match native eager bit-for-bit, when compiled inside a TRITON-configured plan where it
 * is expected to decline to native (it is only run inside a DSP plan at all, as opposed to
 * calling the op directly, to exercise the exact path {@code KernelSpecCatalogConsistencyTest}
 * and a real generation pipeline would).
 *
 * <p>Covers both {@code transposeA}/{@code transposeB} combinations xw_plus_b_bp's own iArgs
 * 0/1 decode (native generic/nn/xw_plus_b.cpp, {@code MatmulContract.h}'s {@code
 * matmulBiasTransposes}) and f32/f64 storage.
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=DspXwPlusBBackwardParityTest \
 *       -Dbackend.artifactId=nd4j-cuda-12.9 \
 *       2&gt;&amp;1 | tee /tmp/dsp-xw-plus-b-bp-parity.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@DisplayName("xw_plus_b_bp native correctness inside a DSP plan (central row only, no lane lowering yet)")
public class DspXwPlusBBackwardParityTest {

    private static final int M = 17, K = 12, N = 24;
    private static final String TRITON_INCLUDE_TYPES = "MATMUL,NORMALIZATION,REDUCTION,ELEMENTWISE";

    @ParameterizedTest(name = "xwPlusBBp_transposeA{0}_transposeB{1}_dtype{2}")
    @CsvSource({
            "false,false,FLOAT",
            "true,false,FLOAT",
            "false,true,FLOAT",
            "true,true,FLOAT",
            "false,false,DOUBLE",
            "true,true,DOUBLE",
    })
    @DisplayName("xw_plus_b_bp inside an AUTO plan matches the analytic gradients")
    public void testXwPlusBBackwardMatchesAnalytic(boolean transposeA, boolean transposeB, DataType dtype) {
        runCase(transposeA, transposeB, dtype, false);
    }

    @ParameterizedTest(name = "xwPlusBBpTriton_transposeA{0}_transposeB{1}_dtype{2}")
    @CsvSource({
            "false,false,FLOAT",
            "true,false,FLOAT",
            "false,true,FLOAT",
            "true,true,FLOAT",
            "false,false,DOUBLE",
            "true,true,DOUBLE",
    })
    @DisplayName("xw_plus_b_bp inside a TRITON plan matches native eager bit-for-bit")
    public void testXwPlusBBackwardInsideTritonPlanMatchesNative(boolean transposeA, boolean transposeB,
                                                                  DataType dtype) {
        runCase(transposeA, transposeB, dtype, true);
    }

    private void runCase(boolean transposeA, boolean transposeB, DataType dtype, boolean tritonPlan) {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);

        long[] xShape = transposeA ? new long[] {K, M} : new long[] {M, K};
        long[] wShape = transposeB ? new long[] {N, K} : new long[] {K, N};
        INDArray xData = randomFrom(xShape, 0x6a09e667, dtype);
        INDArray wData = randomFrom(wShape, 0xbb67ae85, dtype);
        INDArray bData = randomFrom(new long[] {N}, 0x3c6ef372, dtype);
        INDArray gradData = randomFrom(new long[] {M, N}, 0xa54ff53a, dtype);
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", xData);
        placeholders.put("w", wData);
        placeholders.put("b", bData);
        placeholders.put("grad", gradData);
        try {
            Supplier<SameDiff> factory = () -> {
                SameDiff graph = SameDiff.create();
                SDVariable x = graph.placeHolder("x", dtype, xShape);
                SDVariable w = graph.placeHolder("w", dtype, wShape);
                SDVariable b = graph.placeHolder("b", dtype, N);
                SDVariable dLdz = graph.placeHolder("grad", dtype, M, N);
                new XwPlusB(graph, x, w, b, transposeA, transposeB, false).outputVariables()[0].rename("forward");
                SDVariable[] grads = new XwPlusBBp(graph, x, w, b, dLdz, transposeA, transposeB).outputVariables();
                grads[0].rename("dLdx");
                grads[1].rename("dLdw");
                grads[2].rename("dLdb");
                return graph;
            };
            if (tritonPlan) {
                assertMatchesNativeInsideTritonPlan("xw_plus_b_bp", factory, placeholders,
                        "forward", "dLdx", "dLdw", "dLdb");
                return;
            }
            Map<String, INDArray> analytic = analyticReference(xData, wData, bData, gradData, transposeA, transposeB);
            try {
                assertMatchesAnalyticInsideAutoPlan("xw_plus_b_bp " + dtype, factory, placeholders, analytic,
                        dtype == DataType.DOUBLE ? 1e-10 : 1e-4);
            } finally {
                for (INDArray value : analytic.values()) value.close();
            }
        } finally {
            xData.close();
            wData.close();
            bData.close();
            gradData.close();
        }
    }

    /**
     * Runs {@code factory} natively (SLOT_BY_SLOT, the reference) and again inside a
     * TRITON-configured plan, asserting every named output is bit-identical. xw_plus_b_bp has no
     * lane lowering yet (its row is central-only — see this class's own doc), so an island is
     * never expected; this only proves the new row does not corrupt DSP plan compilation or
     * execution, logging the island count for diagnostics rather than hard-asserting on it, the
     * same convention {@code DspNormalizationBitExactTest#assertTritonMatchesNative} uses for a
     * currently-unlowered slot.
     */
    private void assertMatchesNativeInsideTritonPlan(String label, Supplier<SameDiff> factory,
                                                      Map<String, INDArray> placeholders, String... outputNames) {
        Map<String, INDArray> reference = new LinkedHashMap<>();
        try (SameDiff nativeGraph = factory.get()) {
            nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            Map<String, INDArray> outputs = nativeGraph.output(placeholders, outputNames);
            for (String name : outputNames) reference.put(name, outputs.get(name).dup());
        }

        Environment environment = Nd4j.getEnvironment();
        boolean compileAllBefore = environment.tritonCompileAll();
        boolean alwaysCompileBefore = environment.tritonAlwaysCompile();
        String includeTypesBefore = environment.tritonIncludeTypes();
        try {
            environment.setTritonCompileAll(true);
            environment.setTritonAlwaysCompile(true);
            environment.setTritonIncludeTypes(TRITON_INCLUDE_TYPES);
            assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton unavailable — skipping");

            try (SameDiff tritonGraph = factory.get()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                Map<String, INDArray> outputs = tritonGraph.output(placeholders, outputNames);
                for (String name : outputNames) {
                    INDArray expected = reference.get(name);
                    INDArray actual = outputs.get(name);
                    assertEquals(expected.dataType(), actual.dataType(), label + " " + name + " dtype");
                    assertTrue(expected.equalsWithEps(actual, 0.0),
                            label + " " + name + ": " + actual + " != native reference " + expected);
                }
                int islands = 0;
                DspDebugger.PlanReport report = DspDebugger.attach(tritonGraph).analyzePlan();
                for (int seg = 0; seg < report.numSegments; seg++) {
                    islands += DspPlanAssertions.getSegmentIslandUnitCount(tritonGraph, seg);
                }
                log.info("{}: islands={} across {} segment(s) (compiled={})", label, islands, report.numSegments,
                        islands > 0);
            }
        } finally {
            environment.setTritonCompileAll(compileAllBefore);
            environment.setTritonAlwaysCompile(alwaysCompileBefore);
            environment.setTritonIncludeTypes(includeTypesBefore);
            for (INDArray value : reference.values()) value.close();
        }
    }

    /**
     * The gradients of z = op(x) . op(w) + b, computed in DOUBLE from INDArray primitives (never
     * through xw_plus_b / xw_plus_b_bp): with X = op(x) and W = op(w), dL/dX = g . W^T, dL/dW =
     * X^T . g and dL/db = the column sums of g; a transposed operand's gradient is transposed back.
     */
    private static Map<String, INDArray> analyticReference(INDArray x, INDArray w, INDArray b, INDArray g,
                                                           boolean transposeA, boolean transposeB) {
        INDArray xd = x.castTo(DataType.DOUBLE);
        INDArray wd = w.castTo(DataType.DOUBLE);
        INDArray bd = b.castTo(DataType.DOUBLE);
        INDArray gd = g.castTo(DataType.DOUBLE);
        INDArray xEff = transposeA ? xd.transpose() : xd;
        INDArray wEff = transposeB ? wd.transpose() : wd;
        INDArray dLdxEff = gd.mmul(wEff.transpose());
        INDArray dLdwEff = xEff.transpose().mmul(gd);
        Map<String, INDArray> reference = new LinkedHashMap<>();
        reference.put("forward", xEff.mmul(wEff).addiRowVector(bd));
        reference.put("dLdx", (transposeA ? dLdxEff.transpose() : dLdxEff).dup());
        reference.put("dLdw", (transposeB ? dLdwEff.transpose() : dLdwEff).dup());
        reference.put("dLdb", gd.sum(0));
        return reference;
    }

    /**
     * Runs {@code factory} inside an AUTO DSP plan on whichever backend is loaded, three times so
     * the plan freezes and replays, and checks every output against the analytic reference.
     */
    private void assertMatchesAnalyticInsideAutoPlan(String label, Supplier<SameDiff> factory,
                                                     Map<String, INDArray> placeholders,
                                                     Map<String, INDArray> analytic, double eps) {
        String[] outputNames = analytic.keySet().toArray(new String[0]);
        try (SameDiff graph = factory.get()) {
            graph.setGraphExecutionMode(GraphExecutionMode.AUTO);
            for (int step = 0; step < 3; step++) {
                Map<String, INDArray> outputs = graph.output(placeholders, outputNames);
                for (String name : outputNames) {
                    INDArray actual = outputs.get(name);
                    assertEquals(placeholders.get("x").dataType(), actual.dataType(), label + " " + name + " dtype");
                    INDArray expected = analytic.get(name);
                    assertTrue(expected.equalsWithEps(actual.castTo(DataType.DOUBLE), eps),
                            label + " " + name + " step=" + step + ": " + actual + " != analytic " + expected);
                }
            }
        }
    }

    private static INDArray randomFrom(long[] shape, int seed, DataType dtype) {
        long length = 1;
        for (long d : shape) length *= d;
        float[] values = new float[(int) length];
        int state = seed;
        for (int i = 0; i < values.length; i++) {
            state = state * 1664525 + 1013904223;
            values[i] = (((state >>> 8) & 0xffff) / 65536.0f - 0.5f) * 2.0f;
        }
        return Nd4j.createFromArray(values).reshape(shape).castTo(dtype);
    }
}
