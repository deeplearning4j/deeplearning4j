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
package org.nd4j.autodiff.samediff.dsp;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.controlflow.WhereNumpy;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D.Pooling2DType;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * OpenVINO has no single-op floor: ADR-0142's member-count floor in
 * kernelspec::dispatchProfitabilityRejection (RowDispatchStages.cpp) covers only the HOST_CHUNKS
 * lanes that do not declare profitableOnLoneRanges, and OpenVINO declares it. The lane is a
 * delegation lane (ADR-0184) with no native region, so every member of a range it admits is one
 * the lane computes. Any op on the lane's vendor op list can therefore form a one-op OpenVINO
 * segment, and such a segment must run at least as fast as the native op it replaces. This gate
 * covers contractions,
 * convolution and pooling windows, normalizations, reduction programs and data-movement
 * ops. Each case times
 * the steady-state DSP replay of a one-op graph owned by OpenVINO against eager native
 * execution of an identical graph, interleaved, and fails when OpenVINO is more than
 * {@link #MAX_RATIO} slower. A stepped input view adds the boundary staging copy to the
 * OpenVINO side. CPU/native backend only.
 */
@Tag("dsp")
class DspOpenVinoSingleOpPerfGateTest {

    private static final int WARMUP_ITERATIONS = 10;
    private static final int TIMED_ITERATIONS = 30;
    private static final double MAX_RATIO = 1.10;

    /**
     * REDUCE_SUM: a floating SUM. The CPU plugin's Reduce folds in its own order, so OpenVINO's
     * lowering prepares its inputs into native's association (nativeCpuReduceOrder) and reduces
     * them stage by stage, so the segment's sum is native's bit for bit.
     * REDUCE_MAX: a reduction whose result does not depend on its association
     * (reduceMonoidAssociationSensitive), so the lane's Reduce owns it as emitted.
     * REDUCE_SUM_INT32: an integer SUM, which wraps exactly in any order. OpenVINO's lowering
     * sums it in the element's own type, never through the f32 its Reduce node converts to.
     * WHERE_NP: the data-dependent-extent coordinate form AUTO places on OpenVINO (ADR-0144).
     * ADD and TANH: a lone pairwise and a lone transform op, which also form one-op OpenVINO
     * segments because OpenVINO has no single-op floor.
     * SOFTMAX, LAYER_NORM and RMS_NORM: row normalizations whose floating row sums fold in
     * native's association. Native's dedicated row kernel defines that association as a
     * lane/group row-block tree, and OpenVINO's lowering must reproduce it, so these cases time
     * that tree.
     * TANH and SOFTMAX walk Exp or Tanh, which the plugin runs from its own JIT polynomial
     * emitters: they are always on the lane's vendor op list, with no ULP bound against native's
     * libm declared for them yet.
     */
    enum Case { MATMUL, MATMUL_STEPPED_INPUT, CONV2D, MAXPOOL2D, BATCHNORM, REDUCE_SUM, REDUCE_MAX, REDUCE_SUM_INT32,
        CONCAT, GATHER, WHERE_NP, ADD, TANH, SOFTMAX, LAYER_NORM, RMS_NORM }

    private static final int WHERE_NP_LENGTH = 1 << 20;

    @AfterEach
    void tearDown() {
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @ParameterizedTest
    @EnumSource(Case.class)
    void openVinoSingleOpKeepsNativeThroughput(Case c) {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        assumeTrue(backendName.contains("cpu") || backendName.contains("native"),
                "this gate measures the OpenVINO CPU lane against native CPU ops");

        Nd4j.getRandom().setSeed(0x0F5EEDL);
        Map<String, INDArray> inputs = inputsFor(c);
        SameDiff eager = graphFor(c);
        SameDiff dsp = graphFor(c);
        try {
            eager.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            dsp.setDspAutoCompileEnabled(true);
            dsp.setDspNativeAutoCompileEnabled(true);
            dsp.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int i = 0; i < WARMUP_ITERATIONS; i++) {
                runEager(eager, inputs);
                runDsp(dsp, inputs);
            }
            String owner = dsp.dsp().segmentCompiledBackend(0);
            assertTrue(owner.contains("OpenVINO"), c + ": the single-op segment is not owned by OpenVINO: " + owner);

            double[] eagerMs = new double[TIMED_ITERATIONS];
            double[] dspMs = new double[TIMED_ITERATIONS];
            for (int i = 0; i < TIMED_ITERATIONS; i++) {
                long t0 = System.nanoTime();
                runEager(eager, inputs);
                eagerMs[i] = (System.nanoTime() - t0) / 1.0e6;

                long t1 = System.nanoTime();
                runDsp(dsp, inputs);
                dspMs[i] = (System.nanoTime() - t1) / 1.0e6;
            }

            Arrays.sort(eagerMs);
            Arrays.sort(dspMs);
            double eagerMedian = eagerMs[TIMED_ITERATIONS / 2];
            double dspMedian = dspMs[TIMED_ITERATIONS / 2];
            double ratio = dspMedian / eagerMedian;
            System.out.println("DspOpenVinoSingleOpPerfGateTest " + c + " openVinoMedianMs=" + dspMedian
                    + " nativeMedianMs=" + eagerMedian + " ratio=" + ratio);

            assertTrue(ratio <= MAX_RATIO, c + ": the OpenVINO single-op segment takes " + ratio
                    + "x the native op (limit " + MAX_RATIO + "x): " + dspMedian + " ms vs " + eagerMedian + " ms");
        } finally {
            dsp.close();
            eager.close();
        }
    }

    private static void runEager(SameDiff sd, Map<String, INDArray> inputs) {
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            sd.output(inputs, "y");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(true);
        }
    }

    private static void runDsp(SameDiff sd, Map<String, INDArray> inputs) {
        sd.output(inputs, "y");
    }

    private static Map<String, INDArray> inputsFor(Case c) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        switch (c) {
            case MATMUL:
                inputs.put("x", Nd4j.rand(DataType.FLOAT, 256, 1024));
                break;
            case MATMUL_STEPPED_INPUT:
                inputs.put("x", Nd4j.rand(DataType.FLOAT, 256, 2048)
                        .get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2048)));
                break;
            case CONV2D:
                inputs.put("x", Nd4j.randn(DataType.FLOAT, 1, 64, 56, 56));
                break;
            case MAXPOOL2D:
                inputs.put("x", Nd4j.randn(DataType.FLOAT, 8, 64, 112, 112));
                break;
            case BATCHNORM:
                inputs.put("x", Nd4j.randn(DataType.FLOAT, 8, 64, 56, 56));
                break;
            case REDUCE_SUM:
            case REDUCE_MAX:
                inputs.put("x", Nd4j.rand(DataType.FLOAT, 1024, 4096));
                break;
            case REDUCE_SUM_INT32:
                inputs.put("x", Nd4j.rand(DataType.FLOAT, 1024, 4096).subi(0.5).muli(2000).castTo(DataType.INT32));
                break;
            case CONCAT:
                inputs.put("a", Nd4j.rand(DataType.FLOAT, 1024, 1024));
                inputs.put("b", Nd4j.rand(DataType.FLOAT, 1024, 1024));
                break;
            case GATHER:
                inputs.put("indices", Nd4j.rand(DataType.FLOAT, 4096).muli(32000).castTo(DataType.INT32));
                break;
            case WHERE_NP:
                inputs.put("condition", Nd4j.rand(DataType.FLOAT, WHERE_NP_LENGTH).gt(0.5));
                break;
            case ADD:
                inputs.put("a", Nd4j.rand(DataType.FLOAT, 1024, 4096));
                inputs.put("b", Nd4j.rand(DataType.FLOAT, 1024, 4096));
                break;
            case TANH:
            case SOFTMAX:
            case LAYER_NORM:
            case RMS_NORM:
                inputs.put("x", Nd4j.randn(DataType.FLOAT, 1024, 4096));
                break;
            default:
                throw new IllegalArgumentException(c.toString());
        }
        return inputs;
    }

    /** One-op graph with output "y"; each call builds a fresh graph with the same weights. */
    private static SameDiff graphFor(Case c) {
        Nd4j.getRandom().setSeed(0x5EED + c.ordinal());
        SameDiff sd = SameDiff.create();
        switch (c) {
            case MATMUL:
            case MATMUL_STEPPED_INPUT: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 256, 1024);
                SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, 1024, 1024).muli(0.03));
                sd.mmul("y", x, w);
                break;
            }
            case CONV2D: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 64, 56, 56);
                SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, 3, 3, 64, 64).muli(0.05));
                Conv2DConfig cfg = Conv2DConfig.builder()
                        .kH(3).kW(3).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                        .paddingMode(PaddingMode.SAME)
                        .dataFormat(Conv2DConfig.NCHW)
                        .weightsFormat(WeightsFormat.YXIO)
                        .build();
                sd.cnn.conv2d("y", x, w, cfg);
                break;
            }
            case MAXPOOL2D: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 8, 64, 112, 112);
                Pooling2DConfig cfg = Pooling2DConfig.builder()
                        .kH(3).kW(3).sH(2).sW(2).pH(0).pW(0).dH(1).dW(1)
                        .type(Pooling2DType.MAX)
                        .paddingMode(PaddingMode.SAME)
                        .isNHWC(false)
                        .build();
                sd.cnn.maxPooling2d("y", x, cfg);
                break;
            }
            case BATCHNORM: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 8, 64, 56, 56);
                SDVariable mean = sd.var("mean", Nd4j.randn(DataType.FLOAT, 64).muli(0.1));
                SDVariable variance = sd.var("variance", Nd4j.rand(DataType.FLOAT, 64).addi(0.5));
                SDVariable gamma = sd.var("gamma", Nd4j.rand(DataType.FLOAT, 64).addi(0.5));
                SDVariable beta = sd.var("beta", Nd4j.randn(DataType.FLOAT, 64).muli(0.1));
                sd.nn.batchNorm("y", x, mean, variance, gamma, beta, 1e-5, 1);
                break;
            }
            case REDUCE_SUM: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1024, 4096);
                sd.sum("y", x, 1);
                break;
            }
            case REDUCE_MAX: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1024, 4096);
                sd.max("y", x, 1);
                break;
            }
            case REDUCE_SUM_INT32: {
                SDVariable x = sd.placeHolder("x", DataType.INT32, 1024, 4096);
                sd.sum("y", x, 1);
                break;
            }
            case CONCAT: {
                SDVariable a = sd.placeHolder("a", DataType.FLOAT, 1024, 1024);
                SDVariable b = sd.placeHolder("b", DataType.FLOAT, 1024, 1024);
                sd.concat("y", 1, a, b);
                break;
            }
            case GATHER: {
                SDVariable table = sd.var("table", Nd4j.randn(DataType.FLOAT, 32000, 256));
                SDVariable indices = sd.placeHolder("indices", DataType.INT32, 4096);
                sd.gather("y", table, indices, 0);
                break;
            }
            case WHERE_NP: {
                SDVariable condition = sd.placeHolder("condition", DataType.BOOL, WHERE_NP_LENGTH);
                new WhereNumpy(sd, new SDVariable[]{condition}).outputVariables()[0].rename("y");
                break;
            }
            case ADD: {
                SDVariable a = sd.placeHolder("a", DataType.FLOAT, 1024, 4096);
                SDVariable b = sd.placeHolder("b", DataType.FLOAT, 1024, 4096);
                a.add("y", b);
                break;
            }
            case TANH: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1024, 4096);
                sd.math.tanh("y", x);
                break;
            }
            case SOFTMAX: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1024, 4096);
                sd.nn.softmax("y", x, 1);
                break;
            }
            case LAYER_NORM: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1024, 4096);
                SDVariable gain = sd.var("gain", Nd4j.rand(DataType.FLOAT, 4096).addi(0.5));
                SDVariable bias = sd.var("bias", Nd4j.randn(DataType.FLOAT, 4096).muli(0.1));
                sd.nn.layerNorm("y", x, gain, bias, false, 1);
                break;
            }
            case RMS_NORM: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1024, 4096);
                SDVariable gamma = sd.var("gamma", Nd4j.rand(DataType.FLOAT, 4096).addi(0.5));
                sd.nn.rmsNorm("y", x, gamma, 1e-5);
                break;
            }
            default:
                throw new IllegalArgumentException(c.toString());
        }
        sd.setOutputs("y");
        return sd;
    }
}
