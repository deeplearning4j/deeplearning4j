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

package org.eclipse.deeplearning4j.nd4j.autodiff.optimization;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.optimize.GraphOptimizer;
import org.nd4j.autodiff.samediff.optimize.OptimizerSet;
import org.nd4j.autodiff.samediff.optimize.optimizations.PadConvFusionOptimizations;
import org.nd4j.enums.PadMode;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv1D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit and numerical parity tests for {@link PadConvFusionOptimizations}.
 */
public class PadConvFusionOptimizationTest {

    @Test
    void testFoldSymmetricZeroPadIntoConv1D() {
        Nd4j.getRandom().setSeed(12345L);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 8, 32);
        INDArray wArr = Nd4j.randn(DataType.FLOAT, 16, 8, 3);
        INDArray bArr = Nd4j.randn(DataType.FLOAT, 16);
        SDVariable w = sd.constant("w", wArr);
        SDVariable b = sd.constant("b", bArr);
        SDVariable pads = sd.constant("pads", Nd4j.createFromArray(new long[][]{{0, 0}, {0, 0}, {3, 3}}));

        SDVariable padded = sd.nn().pad("padded", x, pads, PadMode.CONSTANT, 0.0);
        Conv1DConfig cfg = Conv1DConfig.builder()
                .k(3)
                .s(1)
                .p(0)
                .d(3)
                .dataFormat(Conv1DConfig.NCW)
                .weightsFormat(WeightsFormat.OIYX)
                .paddingMode(PaddingMode.VALID)
                .build();
        SDVariable out = sd.cnn().conv1d("out", padded, w, b, cfg);

        INDArray input = Nd4j.randn(DataType.FLOAT, 1, 8, 32);
        INDArray expected = sd.outputSingle(Map.of("x", input), out.name());

        List<OptimizerSet> passes = Collections.singletonList(new PadConvFusionOptimizations());
        SameDiff optimized = GraphOptimizer.optimize(sd, Collections.singletonList(out.name()), passes);

        assertFalse(optimized.getOps().values().stream().anyMatch(op -> "pad".equals(op.getOp().opName())),
                "Symmetric zero pad before VALID Conv1D must be folded");
        Conv1D fusedConv = (Conv1D) optimized.getOps().values().stream()
                .filter(op -> op.getOp() instanceof Conv1D)
                .findFirst()
                .orElseThrow()
                .getOp();
        assertEquals(3L, fusedConv.iArgs()[2], "Folded Conv1D pW must equal padBefore");

        INDArray actual = optimized.outputSingle(Map.of("x", input), out.name());
        assertEquals(expected, actual);
    }

    @Test
    void testFoldSymmetricZeroPadIntoConv2D() {
        Nd4j.getRandom().setSeed(54321L);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 4, 10, 12);
        SDVariable w = sd.constant("w", Nd4j.randn(DataType.FLOAT, 6, 4, 3, 3));
        SDVariable b = sd.constant("b", Nd4j.randn(DataType.FLOAT, 6));
        SDVariable pads = sd.constant("pads", Nd4j.createFromArray(new long[][]{{0, 0}, {0, 0}, {1, 1}, {2, 2}}));

        SDVariable padded = sd.nn().pad("padded", x, pads, PadMode.CONSTANT, 0.0);
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(3).kW(3)
                .sH(1).sW(1)
                .pH(0).pW(0)
                .dH(1).dW(1)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OIYX)
                .paddingMode(PaddingMode.VALID)
                .build();
        SDVariable out = sd.cnn().conv2d("out", padded, w, b, cfg);

        INDArray input = Nd4j.randn(DataType.FLOAT, 1, 4, 10, 12);
        INDArray expected = sd.outputSingle(Map.of("x", input), out.name());

        List<OptimizerSet> passes = Collections.singletonList(new PadConvFusionOptimizations());
        SameDiff optimized = GraphOptimizer.optimize(sd, Collections.singletonList(out.name()), passes);

        assertFalse(optimized.getOps().values().stream().anyMatch(op -> "pad".equals(op.getOp().opName())),
                "Symmetric zero pad before VALID Conv2D must be folded");

        INDArray actual = optimized.outputSingle(Map.of("x", input), out.name());
        assertEquals(expected, actual);
    }

    @Test
    void testDoNotFoldAsymmetricOrNonZeroPad() {
        Nd4j.getRandom().setSeed(777L);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 4, 16);
        SDVariable w = sd.constant("w", Nd4j.randn(DataType.FLOAT, 4, 4, 3));
        SDVariable padsAsym = sd.constant("padsAsym", Nd4j.createFromArray(new long[][]{{0, 0}, {0, 0}, {1, 2}}));
        SDVariable paddedAsym = sd.nn().pad("paddedAsym", x, padsAsym, PadMode.CONSTANT, 0.0);
        Conv1DConfig cfg = Conv1DConfig.builder()
                .k(3).s(1).p(0).d(1)
                .dataFormat(Conv1DConfig.NCW)
                .weightsFormat(WeightsFormat.OIYX)
                .paddingMode(PaddingMode.VALID)
                .build();
        SDVariable outAsym = sd.cnn().conv1d("outAsym", paddedAsym, w, cfg);

        SDVariable padsSym = sd.constant("padsSym", Nd4j.createFromArray(new long[][]{{0, 0}, {0, 0}, {1, 1}}));
        SDVariable paddedNonZero = sd.nn().pad("paddedNonZero", x, padsSym, PadMode.CONSTANT, 1.0);
        SDVariable outNonZero = sd.cnn().conv1d("outNonZero", paddedNonZero, w, cfg);

        INDArray input = Nd4j.randn(DataType.FLOAT, 1, 4, 16);
        INDArray expectedAsym = sd.outputSingle(Map.of("x", input), outAsym.name());
        INDArray expectedNonZero = sd.outputSingle(Map.of("x", input), outNonZero.name());

        List<OptimizerSet> passes = Collections.singletonList(new PadConvFusionOptimizations());
        SameDiff optimized = GraphOptimizer.optimize(sd, List.of(outAsym.name(), outNonZero.name()), passes);

        long padCount = optimized.getOps().values().stream().filter(op -> "pad".equals(op.getOp().opName())).count();
        assertEquals(2L, padCount, "Asymmetric and non-zero constant pads must NOT be folded");
        assertTrue(expectedAsym.equalsWithEps(optimized.outputSingle(Map.of("x", input), outAsym.name()), 1e-6));
        assertTrue(expectedNonZero.equalsWithEps(optimized.outputSingle(Map.of("x", input), outNonZero.name()), 1e-6));
    }
}
