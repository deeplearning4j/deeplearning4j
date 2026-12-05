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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AvgPooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

/**
 * The pooling ops' padding flag ({@code maxpool2d}/{@code avgpool2d} iArg 8) is a boolean in the native op:
 * {@code generic/nn/pooling/maxpool2d.cpp} and {@code avgpool2d.cpp} do {@code if (isSameMode) calcPadding2D(...)},
 * so {@link PaddingMode#CAUSAL} (index 2, which {@code Pooling2DConfig} emits) pools exactly like
 * {@link PaddingMode#SAME}. Every other consumer of the op reads the flag through the central
 * {@code ConvolutionContract} (platform helpers through {@code describeEagerConvolutionContract}, compiled DSP lanes
 * through the row dispatch), which must decode it the same way: a CAUSAL pool equals the SAME pool bit for bit on
 * the native op, with platform helpers, and through the DSP plan.
 */
@Isolated("Toggles the process-wide helper switch")
public class PoolingPaddingModeFlagParityTest {

    private static final long BATCH = 2, CHANNELS = 3, HEIGHT = 7, WIDTH = 6, KERNEL = 3, STRIDE = 2;
    private static final int EXECUTIONS = 4;

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (boolean max : new boolean[]{true, false}) {
            for (boolean nhwc : new boolean[]{false, true}) {
                cases.add(Arguments.of(max ? "maxpool2d" : "avgpool2d", nhwc ? "NHWC" : "NCHW"));
            }
        }
        return cases.stream();
    }

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    private static Pooling2DConfig config(PaddingMode mode, boolean nhwc) {
        return Pooling2DConfig.builder().kH(KERNEL).kW(KERNEL).sH(STRIDE).sW(STRIDE)
                .paddingMode(mode).isNHWC(nhwc).build();
    }

    private static INDArray eager(boolean max, INDArray input, PaddingMode mode, boolean nhwc) {
        DynamicCustomOp op = max ? new MaxPooling2D(input, config(mode, nhwc))
                : new AvgPooling2D(input, config(mode, nhwc));
        return Nd4j.exec(op)[0];
    }

    private static INDArray planned(boolean max, INDArray input, PaddingMode mode, boolean nhwc) {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, input.shape());
            SDVariable out = max ? new MaxPooling2D(sd, x, config(mode, nhwc)).outputVariables()[0]
                    : new AvgPooling2D(sd, x, config(mode, nhwc)).outputVariables()[0];
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            INDArray result = null;
            for (int run = 0; run < EXECUTIONS; run++) {
                result = sd.output(Collections.singletonMap("x", input), out.name()).get(out.name()).dup();
            }
            return result;
        }
    }

    @ParameterizedTest(name = "{0}_{1}")
    @MethodSource("cases")
    void causalFlagPoolsAsSameOnEveryPath(String opName, String layout) {
        final boolean max = "maxpool2d".equals(opName);
        final boolean nhwc = "NHWC".equals(layout);
        long[] shape = nhwc ? new long[]{BATCH, HEIGHT, WIDTH, CHANNELS} : new long[]{BATCH, CHANNELS, HEIGHT, WIDTH};
        INDArray input = Nd4j.rand(DataType.FLOAT, shape).subi(0.5);

        INDArray same = withHelpers(false, () -> eager(max, input, PaddingMode.SAME, nhwc));
        String ctx = opName + "/" + layout;
        assertSame(same, withHelpers(false, () -> eager(max, input, PaddingMode.CAUSAL, nhwc)),
                ctx + ": native op, CAUSAL flag");
        assertSame(same, withHelpers(true, () -> eager(max, input, PaddingMode.CAUSAL, nhwc)),
                ctx + ": platform helper, CAUSAL flag");
        assertSame(same, withHelpers(true, () -> planned(max, input, PaddingMode.CAUSAL, nhwc)),
                ctx + ": DSP plan, CAUSAL flag");
        assertSame(same, withHelpers(true, () -> planned(max, input, PaddingMode.SAME, nhwc)),
                ctx + ": DSP plan, SAME flag");
    }

    private static void assertSame(INDArray expected, INDArray actual, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        assertArrayEquals(expected.dup('c').data().asFloat(), actual.dup('c').data().asFloat(), 1e-6f,
                what + ": values");
    }
}
