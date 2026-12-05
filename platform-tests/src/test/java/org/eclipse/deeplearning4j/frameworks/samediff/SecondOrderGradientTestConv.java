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

package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AdaptiveMaxPooling2DBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNormDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv1DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv3DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv3DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DepthwiseConv2DBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Im2colBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.LocalResponseNormalizationDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling3DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.SConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.SConv2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.LocalResponseNormalizationConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling3DConfig;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Second-order gradient checks for the 13 convolution/pooling/LRN/batchnorm backward ops whose
 * {@code doDiff} was implemented for grad-of-grad support: {@link Im2colBp}, {@link BatchNormDerivative},
 * {@link Conv1DDerivative}, {@link Conv2DDerivative}, {@link Conv3DDerivative}, {@link DeConv2DDerivative},
 * {@link DeConv3DDerivative}, {@link DepthwiseConv2DBp}, {@link Im2colBp}, {@link LocalResponseNormalizationDerivative},
 * {@link Pooling2DDerivative}, {@link AdaptiveMaxPooling2DBp}, {@link Pooling3DDerivative}, {@link SConv2DDerivative}.
 * For each op, builds {@code loss = sum(bpOp(...) * w)} (one weight per bp-op output for the multi-output
 * conv-family ops) and verifies the analytic {@code doDiff} against GradCheckUtil's numerical second
 * derivative. Input values are fixed, deterministic (linspace-based) and chosen to stay clear of every
 * op's non-smooth points (MAX-pool ties, LRN/PNORM at 0): MAX-mode pooling inputs are strictly monotonic
 * so no two elements in any window can tie, and PNORM inputs are kept strictly positive.
 */
public class SecondOrderGradientTestConv extends BaseNd4jTestWithBackends {

    private DataType initialType;

    @BeforeEach
    public void before() {
        initialType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    public void after() {
        Nd4j.setDataType(initialType);
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("secondOrderOps")
    public void testSecondOrderGradient(Nd4jBackend backend, String opName, Supplier<SameDiff> builder) {
        SameDiff sd = builder.get();
        assertTrue(GradCheckUtil.checkGradients(sd, null), "Second-order gradient check failed for " + opName);
    }

    private static Stream<Arguments> secondOrderOps() {
        List<OpCase> cases = opCases();
        return BACKENDS.stream().flatMap(backend ->
                cases.stream().map(c -> Arguments.of(backend, c.name, c.builder)));
    }

    private static final class OpCase {
        final String name;
        final Supplier<SameDiff> builder;

        OpCase(String name, Supplier<SameDiff> builder) {
            this.name = name;
            this.builder = builder;
        }
    }

    private static List<OpCase> opCases() {
        List<OpCase> cases = new ArrayList<>();
        cases.add(new OpCase("Im2colBp", SecondOrderGradientTestConv::buildIm2colBp));
        cases.add(new OpCase("Conv2DDerivative_NCHW_bias_valid", SecondOrderGradientTestConv::buildConv2DDerivativeNchwBias));
        cases.add(new OpCase("Conv2DDerivative_NHWC_noBias_same", SecondOrderGradientTestConv::buildConv2DDerivativeNhwcNoBiasSame));
        cases.add(new OpCase("Conv1DDerivative", SecondOrderGradientTestConv::buildConv1DDerivative));
        cases.add(new OpCase("Conv3DDerivative", SecondOrderGradientTestConv::buildConv3DDerivative));
        cases.add(new OpCase("DeConv2DDerivative", SecondOrderGradientTestConv::buildDeConv2DDerivative));
        cases.add(new OpCase("DeConv3DDerivative", SecondOrderGradientTestConv::buildDeConv3DDerivative));
        cases.add(new OpCase("DepthwiseConv2DBp", SecondOrderGradientTestConv::buildDepthwiseConv2DBp));
        cases.add(new OpCase("SConv2DDerivative_depthwiseOnly", SecondOrderGradientTestConv::buildSConv2DDerivativeDepthwiseOnly));
        cases.add(new OpCase("SConv2DDerivative_full", SecondOrderGradientTestConv::buildSConv2DDerivativeFull));
        cases.add(new OpCase("Pooling2DDerivative_AVG", SecondOrderGradientTestConv::buildPooling2DDerivativeAvg));
        cases.add(new OpCase("Pooling2DDerivative_PNORM", SecondOrderGradientTestConv::buildPooling2DDerivativePnorm));
        cases.add(new OpCase("Pooling2DDerivative_MAX", SecondOrderGradientTestConv::buildPooling2DDerivativeMax));
        cases.add(new OpCase("AdaptiveMaxPooling2DBp", SecondOrderGradientTestConv::buildAdaptiveMaxPooling2DBp));
        cases.add(new OpCase("Pooling3DDerivative_AVG", SecondOrderGradientTestConv::buildPooling3DDerivativeAvg));
        cases.add(new OpCase("Pooling3DDerivative_MAX", SecondOrderGradientTestConv::buildPooling3DDerivativeMax));
        cases.add(new OpCase("LocalResponseNormalizationDerivative", SecondOrderGradientTestConv::buildLocalResponseNormalizationDerivative));
        cases.add(new OpCase("BatchNormDerivative_withGammaBeta", SecondOrderGradientTestConv::buildBatchNormDerivativeWithGammaBeta));
        cases.add(new OpCase("BatchNormDerivative_minimal", SecondOrderGradientTestConv::buildBatchNormDerivativeMinimal));
        cases.add(new OpCase("LocalResponseNormalizationDerivative_arrayInput", SecondOrderGradientTestConv::buildLocalResponseNormalizationDerivativeArrayInput));
        cases.add(new OpCase("Pooling3DDerivative_arrayInput", SecondOrderGradientTestConv::buildPooling3DDerivativeArrayInput));
        cases.add(new OpCase("BatchNormDerivative_arrayInput", SecondOrderGradientTestConv::buildBatchNormDerivativeArrayInput));
        cases.add(new OpCase("SConv2DDerivative_arrayInput", SecondOrderGradientTestConv::buildSConv2DDerivativeArrayInput));
        cases.add(new OpCase("AdaptiveMaxPooling2DBp_arrayInput", SecondOrderGradientTestConv::buildAdaptiveMaxPooling2DBpArrayInput));
        return cases;
    }

    private static SDVariable var(SameDiff sd, String name, double lower, double step, long... shape) {
        long len = 1;
        for (long d : shape) {
            len *= d;
        }
        return sd.var(name, Nd4j.linspace(DataType.DOUBLE, lower, step, len).reshape(shape));
    }

    private static SameDiff buildIm2colBp() {
        SameDiff sd = SameDiff.create();
        SDVariable input = var(sd, "input", 0.1, 0.05, 1, 1, 4, 4);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        SDVariable gradAtOutput = var(sd, "gradAtOutput", 0.2, -0.03, 1, 1, 2, 2, 3, 3);
        SDVariable out = new Im2colBp(sd, input, gradAtOutput, cfg).outputVariable();
        SDVariable w = var(sd, "w", 0.15, 0.02, 1, 1, 4, 4);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildConv2DDerivativeNchwBias() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.03, 1, 1, 4, 4);
        SDVariable wt = var(sd, "wt", 0.2, 0.02, 2, 2, 1, 2); // [kH,kW,iC,oC]
        SDVariable bias = var(sd, "bias", 0.05, 0.01, 2);
        SDVariable eps = var(sd, "eps", 0.3, -0.02, 1, 2, 3, 3); // [bS,oC,oH,oW]
        Conv2DConfig cfg = Conv2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        SDVariable[] outs = Conv2DDerivative.derivativeBuilder().sameDiff(sd).config(cfg)
                .inputFunctions(new SDVariable[]{x, wt, bias, eps}).build().outputVariables();
        SDVariable w1 = var(sd, "w1", 0.1, 0.01, 1, 1, 4, 4);
        SDVariable w2 = var(sd, "w2", 0.15, 0.02, 2, 2, 1, 2);
        SDVariable w3 = var(sd, "w3", 0.05, 0.03, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum())
                .add(outs[2].mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildConv2DDerivativeNhwcNoBiasSame() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.12, 0.025, 1, 4, 4, 1); // NHWC [bS,iH,iW,iC]
        SDVariable wt = var(sd, "wt", 0.18, 0.015, 2, 2, 1, 2);
        SDVariable eps = var(sd, "eps", 0.22, -0.018, 1, 4, 4, 2); // SAME + stride 1 -> oH=oW=iH=iW
        Conv2DConfig cfg = Conv2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.SAME).dataFormat(Conv2DConfig.NHWC).build();
        SDVariable[] outs = Conv2DDerivative.derivativeBuilder().sameDiff(sd).config(cfg)
                .inputFunctions(new SDVariable[]{x, wt, eps}).build().outputVariables();
        SDVariable w1 = var(sd, "w1", 0.11, 0.012, 1, 4, 4, 1);
        SDVariable w2 = var(sd, "w2", 0.16, 0.018, 2, 2, 1, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildConv1DDerivative() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.03, 1, 1, 5);
        SDVariable wt = var(sd, "wt", 0.2, 0.02, 2, 1, 2); // [kW,iC,oC]
        SDVariable bias = var(sd, "bias", 0.05, 0.015, 2);
        SDVariable eps = var(sd, "eps", 0.3, -0.02, 1, 2, 4);
        Conv1DConfig cfg = Conv1DConfig.builder().k(2).s(1).p(0).d(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv1DConfig.NCW).build();
        SDVariable[] outs = new Conv1DDerivative(sd, new SDVariable[]{x, wt, bias, eps}, cfg).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.11, 0.01, 1, 1, 5);
        SDVariable w2 = var(sd, "w2", 0.17, 0.018, 2, 1, 2);
        SDVariable w3 = var(sd, "w3", 0.06, 0.02, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum())
                .add(outs[2].mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildConv3DDerivative() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 1, 1, 3, 3, 3);
        SDVariable wt = var(sd, "wt", 0.2, 0.015, 2, 2, 2, 1, 2); // [kD,kH,kW,iC,oC]
        SDVariable bias = var(sd, "bias", 0.05, 0.02, 2);
        SDVariable eps = var(sd, "eps", 0.3, -0.015, 1, 2, 2, 2, 2);
        Conv3DConfig cfg = Conv3DConfig.builder().kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(1).dH(1).dW(1).paddingMode(PaddingMode.VALID).dataFormat(Conv3DConfig.NCDHW).biasUsed(true).build();
        SDVariable[] outs = Conv3DDerivative.derivativeBuilder().sameDiff(sd).conv3DConfig(cfg)
                .inputFunctions(new SDVariable[]{x, wt, bias, eps}).build().outputVariables();
        SDVariable w1 = var(sd, "w1", 0.11, 0.01, 1, 1, 3, 3, 3);
        SDVariable w2 = var(sd, "w2", 0.16, 0.012, 2, 2, 2, 1, 2);
        SDVariable w3 = var(sd, "w3", 0.07, 0.02, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum())
                .add(outs[2].mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildDeConv2DDerivative() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.025, 1, 1, 3, 3);
        SDVariable wt = var(sd, "wt", 0.2, 0.018, 2, 2, 2, 1); // [kH,kW,oC,iC]
        SDVariable bias = var(sd, "bias", 0.05, 0.02, 2);
        SDVariable eps = var(sd, "eps", 0.3, -0.016, 1, 2, 4, 4); // deconv VALID stride1: o=(i-1)*s+k=4
        DeConv2DConfig cfg = DeConv2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .isSameMode(false).dataFormat(DeConv2DConfig.NCHW).build();
        SDVariable[] outs = DeConv2DDerivative.derivativeBuilder().sameDiff(sd).config(cfg)
                .inputs(new SDVariable[]{x, wt, bias, eps}).build().outputVariables();
        SDVariable w1 = var(sd, "w1", 0.11, 0.012, 1, 1, 3, 3);
        SDVariable w2 = var(sd, "w2", 0.17, 0.015, 2, 2, 2, 1);
        SDVariable w3 = var(sd, "w3", 0.06, 0.018, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum())
                .add(outs[2].mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildDeConv3DDerivative() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 1, 1, 2, 2, 2);
        SDVariable wt = var(sd, "wt", 0.2, 0.016, 2, 2, 2, 2, 1); // [kD,kH,kW,oC,iC]
        SDVariable bias = var(sd, "bias", 0.05, 0.02, 2);
        SDVariable eps = var(sd, "eps", 0.3, -0.012, 1, 2, 3, 3, 3); // o=(2-1)*1+2=3
        DeConv3DConfig cfg = DeConv3DConfig.builder().kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(1).dH(1).dW(1).isSameMode(false).dataFormat(DeConv3DConfig.NCDHW).build();
        SDVariable[] outs = new DeConv3DDerivative(sd, x, wt, bias, eps, cfg).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.11, 0.01, 1, 1, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", 0.16, 0.013, 2, 2, 2, 2, 1);
        SDVariable w3 = var(sd, "w3", 0.07, 0.017, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum())
                .add(outs[2].mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildDepthwiseConv2DBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.03, 1, 1, 4, 4);
        SDVariable wt = var(sd, "wt", 0.2, 0.02, 2, 2, 1, 2); // [kH,kW,iC,mC]
        SDVariable bias = var(sd, "bias", 0.05, 0.01, 2); // [iC*mC]
        SDVariable eps = var(sd, "eps", 0.3, -0.02, 1, 2, 3, 3);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        SDVariable[] outs = new DepthwiseConv2DBp(sd, x, wt, bias, eps, cfg).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.11, 0.01, 1, 1, 4, 4);
        SDVariable w2 = var(sd, "w2", 0.15, 0.02, 2, 2, 1, 2);
        SDVariable w3 = var(sd, "w3", 0.05, 0.03, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum())
                .add(outs[2].mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSConv2DDerivativeDepthwiseOnly() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.03, 1, 1, 4, 4);
        SDVariable eps = var(sd, "eps", 0.3, -0.02, 1, 2, 3, 3);
        SDVariable wD = var(sd, "wD", 0.2, 0.02, 2, 2, 1, 2); // [kH,kW,iC,mC]
        Conv2DConfig cfg = Conv2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        // SConv2DDerivative's own inputs are [x, eps, wD] (eps second, matching sconv2d_bp's native order).
        SDVariable[] outs = SConv2DDerivative.sDerviativeBuilder().sameDiff(sd).conv2DConfig(cfg)
                .inputFunctions(new SDVariable[]{x, eps, wD}).build().outputVariables();
        SDVariable w1 = var(sd, "w1", 0.11, 0.01, 1, 1, 4, 4);
        SDVariable w2 = var(sd, "w2", 0.15, 0.02, 2, 2, 1, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSConv2DDerivativeFull() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.025, 1, 1, 4, 4);
        SDVariable eps = var(sd, "eps", 0.3, -0.015, 1, 3, 3, 3);
        SDVariable wD = var(sd, "wD", 0.2, 0.02, 2, 2, 1, 2); // [kH,kW,iC,mC]
        SDVariable wP = var(sd, "wP", 0.15, 0.018, 1, 1, 2, 3); // [1,1,iC*mC,oC]
        SDVariable bias = var(sd, "bias", 0.05, 0.02, 3);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        SDVariable[] outs = SConv2DDerivative.sDerviativeBuilder().sameDiff(sd).conv2DConfig(cfg)
                .inputFunctions(new SDVariable[]{x, eps, wD, wP, bias}).build().outputVariables();
        SDVariable w1 = var(sd, "w1", 0.11, 0.01, 1, 1, 4, 4);
        SDVariable w2 = var(sd, "w2", 0.16, 0.014, 2, 2, 1, 2);
        SDVariable w3 = var(sd, "w3", 0.12, 0.016, 1, 1, 2, 3);
        SDVariable w4 = var(sd, "w4", 0.06, 0.02, 3);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildPooling2DDerivativeAvg() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.03, 1, 1, 4, 4);
        SDVariable g = var(sd, "g", 0.3, -0.02, 1, 1, 3, 3);
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).isNHWC(false).type(Pooling2D.Pooling2DType.AVG)
                .divisor(Pooling2D.Divisor.EXCLUDE_PADDING).build();
        SDVariable out = Pooling2DDerivative.derivativeBuilder().sameDiff(sd)
                .inputs(new SDVariable[]{x, g}).config(cfg).build().outputVariable();
        SDVariable w = var(sd, "w", 0.11, 0.01, 1, 1, 4, 4);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildPooling2DDerivativePnorm() {
        SameDiff sd = SameDiff.create();
        // kept strictly positive: PNORM's phi(x)=sign(x)*|x|^(p-1) and phi'(x)=(p-1)*|x|^(p-2) both have a
        // kink at x=0.
        SDVariable x = var(sd, "x", 0.4, 0.07, 1, 1, 4, 4);
        SDVariable g = var(sd, "g", 0.3, -0.02, 1, 1, 3, 3);
        // extra is truncated to an int by the native op's iArgs (Pooling2DConfig's own javadoc), so only an
        // integer-valued p is numerically meaningful here; p=2 is the canonical pnorm-pooling exponent.
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).isNHWC(false).type(Pooling2D.Pooling2DType.PNORM).extra(2.0).build();
        SDVariable out = Pooling2DDerivative.derivativeBuilder().sameDiff(sd)
                .inputs(new SDVariable[]{x, g}).config(cfg).build().outputVariable();
        SDVariable w = var(sd, "w", 0.11, 0.01, 1, 1, 4, 4);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildPooling2DDerivativeMax() {
        SameDiff sd = SameDiff.create();
        // strictly monotonic (linspace, nonzero step) -> every element is distinct, so no 2x2 window can
        // have a tied argmax.
        SDVariable x = var(sd, "x", 0.1, 0.057, 1, 1, 4, 4);
        SDVariable g = var(sd, "g", 0.3, -0.023, 1, 1, 3, 3);
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).isNHWC(false).type(Pooling2D.Pooling2DType.MAX).build();
        SDVariable out = Pooling2DDerivative.derivativeBuilder().sameDiff(sd)
                .inputs(new SDVariable[]{x, g}).config(cfg).build().outputVariable();
        SDVariable w = var(sd, "w", 0.11, 0.01, 1, 1, 4, 4);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAdaptiveMaxPooling2DBp() {
        SameDiff sd = SameDiff.create();
        SDVariable input = var(sd, "input", 0.1, 0.057, 1, 1, 4, 4);
        SDVariable gradOut = var(sd, "gradOut", 0.3, -0.023, 1, 1, 2, 2);
        SDVariable out = new AdaptiveMaxPooling2DBp(sd, input, gradOut, 2, 2, true).outputVariable();
        SDVariable w = var(sd, "w", 0.11, 0.01, 1, 1, 4, 4);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildPooling3DDerivativeAvg() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 1, 1, 3, 3, 3);
        SDVariable g = var(sd, "g", 0.3, -0.015, 1, 1, 2, 2, 2);
        Pooling3DConfig cfg = Pooling3DConfig.builder().kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(1).dH(1).dW(1).isSameMode(false).isNCDHW(true).type(Pooling3D.Pooling3DType.AVG).build();
        SDVariable out = Pooling3DDerivative.derivativeBuilder().sameDiff(sd)
                .inputs(new SDVariable[]{x, g}).pooling3DConfig(cfg).inPlace(false).build().outputVariable();
        SDVariable w = var(sd, "w", 0.11, 0.01, 1, 1, 3, 3, 3);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildPooling3DDerivativeMax() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.037, 1, 1, 3, 3, 3);
        SDVariable g = var(sd, "g", 0.3, -0.021, 1, 1, 2, 2, 2);
        Pooling3DConfig cfg = Pooling3DConfig.builder().kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(1).dH(1).dW(1).isSameMode(false).isNCDHW(true).type(Pooling3D.Pooling3DType.MAX).build();
        SDVariable out = Pooling3DDerivative.derivativeBuilder().sameDiff(sd)
                .inputs(new SDVariable[]{x, g}).pooling3DConfig(cfg).inPlace(false).build().outputVariable();
        SDVariable w = var(sd, "w", 0.11, 0.01, 1, 1, 3, 3, 3);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildLocalResponseNormalizationDerivative() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.3, 0.05, 1, 2, 1, 6);
        SDVariable g = var(sd, "g", 0.2, -0.03, 1, 2, 1, 6);
        // asymmetric window (depth=1 before, depthAfter=2 after) to exercise the forward-vs-mirrored window
        // distinction (W(j) != M(j)) rather than the degenerate symmetric case.
        LocalResponseNormalizationConfig cfg = LocalResponseNormalizationConfig.builder()
                .alpha(0.5).beta(0.75).bias(1.0).depth(1).depthAfter(2).build();
        SDVariable out = LocalResponseNormalizationDerivative.derivativeBuilder().sameDiff(sd)
                .inputFunctions(new SDVariable[]{x, g}).inPlace(false).config(cfg).build().outputVariable();
        SDVariable w = var(sd, "w", 0.12, 0.02, 1, 2, 1, 6);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildBatchNormDerivativeWithGammaBeta() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.3, 0.04, 1, 2, 2, 2);
        SDVariable mean = var(sd, "mean", 0.1, 0.02, 1, 2, 1, 1);
        SDVariable variance = var(sd, "variance", 0.5, 0.03, 1, 2, 1, 1);
        SDVariable gamma = var(sd, "gamma", 0.8, 0.05, 1, 2, 1, 1);
        SDVariable beta = var(sd, "beta", 0.05, 0.01, 1, 2, 1, 1);
        SDVariable g = var(sd, "g", 0.2, -0.025, 1, 2, 2, 2);
        SDVariable[] outs = BatchNormDerivative.derivativeBuilder().sameDiff(sd)
                .inputFunctions(new SDVariable[]{x, mean, variance, gamma, beta, g})
                .applyGamma(true).applyBeta(true).epsilon(1e-3).axis(new int[]{1}).build().outputVariables();
        // outs = [dLdI, dLdM, dLdV, dLdG, dLdB]; dLdM/dLdV are hardcoded to 0 by the native op regardless of
        // any input (see BatchNormDerivative.doDiff's comment), so they are omitted from the loss as inert.
        SDVariable w1 = var(sd, "w1", 0.11, 0.01, 1, 2, 2, 2);
        SDVariable w4 = var(sd, "w4", 0.09, 0.012, 1, 2, 1, 1);
        SDVariable w5 = var(sd, "w5", 0.04, 0.008, 1, 2, 1, 1);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildBatchNormDerivativeMinimal() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.35, 0.045, 1, 2, 2, 2);
        SDVariable mean = var(sd, "mean", 0.12, 0.018, 1, 2, 1, 1);
        SDVariable variance = var(sd, "variance", 0.45, 0.025, 1, 2, 1, 1);
        SDVariable g = var(sd, "g", 0.22, -0.02, 1, 2, 2, 2);
        SDVariable[] outs = BatchNormDerivative.derivativeBuilder().sameDiff(sd)
                .inputFunctions(new SDVariable[]{x, mean, variance, g})
                .applyGamma(false).applyBeta(false).epsilon(1e-3).axis(new int[]{1}).build().outputVariables();
        SDVariable w1 = var(sd, "w1", 0.1, 0.01, 1, 2, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum();
        loss.markAsLoss();
        return sd;
    }

    // ARRAY-input variants below: the bp-op input is the OUTPUT of an upstream op (.add(0.0) on a leaf),
    // not a VARIABLE/CONSTANT with a statically-known shape - this is VariableType.ARRAY, whose
    // getShape() is always null, reproducing how a real model's bp-op inputs are routinely the ARRAY
    // outputs of earlier layers rather than leaves with resolvable shapes.

    private static SameDiff buildLocalResponseNormalizationDerivativeArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable xLeaf = var(sd, "xLeaf", 0.3, 0.05, 1, 2, 1, 6);
        SDVariable x = xLeaf.add(0.0);
        SDVariable g = var(sd, "g", 0.2, -0.03, 1, 2, 1, 6);
        LocalResponseNormalizationConfig cfg = LocalResponseNormalizationConfig.builder()
                .alpha(0.5).beta(0.75).bias(1.0).depth(1).depthAfter(2).build();
        SDVariable out = LocalResponseNormalizationDerivative.derivativeBuilder().sameDiff(sd)
                .inputFunctions(new SDVariable[]{x, g}).inPlace(false).config(cfg).build().outputVariable();
        SDVariable w = var(sd, "w", 0.12, 0.02, 1, 2, 1, 6);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildPooling3DDerivativeArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable xLeaf = var(sd, "xLeaf", 0.1, 0.02, 1, 1, 3, 3, 3);
        SDVariable x = xLeaf.add(0.0);
        SDVariable g = var(sd, "g", 0.3, -0.015, 1, 1, 2, 2, 2);
        Pooling3DConfig cfg = Pooling3DConfig.builder().kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(1).dH(1).dW(1).isSameMode(false).isNCDHW(true).type(Pooling3D.Pooling3DType.AVG).build();
        SDVariable out = Pooling3DDerivative.derivativeBuilder().sameDiff(sd)
                .inputs(new SDVariable[]{x, g}).pooling3DConfig(cfg).inPlace(false).build().outputVariable();
        SDVariable w = var(sd, "w", 0.11, 0.01, 1, 1, 3, 3, 3);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildBatchNormDerivativeArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "xLeaf", 0.3, 0.04, 1, 2, 2, 2).add(0.0);
        SDVariable mean = var(sd, "meanLeaf", 0.1, 0.02, 1, 2, 1, 1).add(0.0);
        SDVariable variance = var(sd, "varianceLeaf", 0.5, 0.03, 1, 2, 1, 1).add(0.0);
        SDVariable gamma = var(sd, "gammaLeaf", 0.8, 0.05, 1, 2, 1, 1).add(0.0);
        SDVariable beta = var(sd, "beta", 0.05, 0.01, 1, 2, 1, 1);
        SDVariable g = var(sd, "g", 0.2, -0.025, 1, 2, 2, 2);
        SDVariable[] outs = BatchNormDerivative.derivativeBuilder().sameDiff(sd)
                .inputFunctions(new SDVariable[]{x, mean, variance, gamma, beta, g})
                .applyGamma(true).applyBeta(true).epsilon(1e-3).axis(new int[]{1}).build().outputVariables();
        SDVariable w1 = var(sd, "w1", 0.11, 0.01, 1, 2, 2, 2);
        SDVariable w4 = var(sd, "w4", 0.09, 0.012, 1, 2, 1, 1);
        SDVariable w5 = var(sd, "w5", 0.04, 0.008, 1, 2, 1, 1);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum());
        loss.markAsLoss();
        return sd;
    }

    // SConv2DDerivative's wP-vs-bias disambiguation and AdaptiveMaxPooling2DBp's adaptive
    // kernel/stride derivation are both driven by dynamic graph values (hasPointWeights recorded
    // at SConv2D's construction time and propagated through doDiff; adaptive_maxpool2d_bp_bp's own
    // runtime window computation) rather than a static shape read, so they gradcheck successfully
    // even when the relevant input is ARRAY-typed (unresolved).

    private static SameDiff buildSConv2DDerivativeArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.025, 1, 1, 4, 4);
        // Without pointwise weights, output channels are input channels times the depth multiplier: 1 * 2.
        SDVariable eps = var(sd, "eps", 0.3, -0.015, 1, 2, 3, 3);
        SDVariable wD = var(sd, "wD", 0.2, 0.02, 2, 2, 1, 2);
        SDVariable biasArray = var(sd, "biasLeaf", 0.05, 0.02, 2).add(0.0);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        // bias (not pointWeights) is the 4th constructor arg, and it is ARRAY-typed: doDiff must
        // recover hasPointWeights=false from SConv2D's own construction-time field, not from eps's
        // shape.
        SConv2D sconv2d = new SConv2D(sd, x, wD, null, biasArray, cfg);
        List<SDVariable> gradAtOutput = new ArrayList<>();
        gradAtOutput.add(eps);
        SDVariable[] outs = sconv2d.doDiff(gradAtOutput).toArray(new SDVariable[0]);
        SDVariable w1 = var(sd, "w1", 0.11, 0.01, 1, 1, 4, 4);
        SDVariable loss = outs[0].mul(w1).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAdaptiveMaxPooling2DBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable input = var(sd, "inputLeaf", 0.1, 0.057, 1, 1, 4, 4).add(0.0);
        SDVariable gradOut = var(sd, "gradOut", 0.3, -0.023, 1, 1, 2, 2);
        SDVariable out = new AdaptiveMaxPooling2DBp(sd, input, gradOut, 2, 2, true).outputVariable();
        SDVariable w = var(sd, "w", 0.11, 0.01, 1, 1, 4, 4);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }
}
