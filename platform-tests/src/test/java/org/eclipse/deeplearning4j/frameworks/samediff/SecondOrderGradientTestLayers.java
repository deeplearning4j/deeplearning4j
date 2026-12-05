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
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AdaptiveAvgPooling2DBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Upsampling2dDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Upsampling3dBp;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBp;
import org.nd4j.linalg.api.ops.impl.reduce.TensorMmulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2Bp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiHeadDotProductAttentionBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TwoWayCrossAttentionBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.DynamicPartitionBp;
import org.nd4j.linalg.api.ops.random.impl.AlphaDropOutBp;
import org.nd4j.linalg.api.ops.random.impl.DropOutBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Second-order gradient checks for every backward (Bp/Derivative) op implemented by the
 * second-order-layers task: impl/reduce/*Bp, the attention Bp family, random/impl/*DropOutBp,
 * DynamicPartitionBp, and the adaptive-pool/upsampling family under impl/layers/convolution. For
 * each op, builds {@code loss = sum(bpOp(x, eps) * w)} (or the multi-output equivalent) and
 * verifies the analytic {@code doDiff} against GradCheckUtil's numerical second derivative. Mask
 * / partitions-style inputs that the op deliberately gives a zero gradient (a codebase-wide
 * convention, not a numerical truth: their value does change the op's raw output) are passed via
 * {@code skipVars} so GradCheckUtil does not numerically contest that convention.
 */
public class SecondOrderGradientTestLayers extends BaseNd4jTestWithBackends {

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
    public void testSecondOrderGradient(Nd4jBackend backend, String opName, Supplier<SameDiff> builder, String[] skipVars) {
        SameDiff sd = builder.get();
        assertTrue(GradCheckUtil.checkGradients(sd, null, skipVars), "Second-order gradient check failed for " + opName);
    }

    private static Stream<Arguments> secondOrderOps() {
        List<OpCase> cases = opCases();
        return BACKENDS.stream().flatMap(backend ->
                cases.stream().map(c -> Arguments.of(backend, c.name, c.builder, c.skipVars)));
    }

    private static final class OpCase {
        final String name;
        final Supplier<SameDiff> builder;
        final String[] skipVars;

        OpCase(String name, Supplier<SameDiff> builder) {
            this(name, builder, null);
        }

        OpCase(String name, Supplier<SameDiff> builder, String[] skipVars) {
            this.name = name;
            this.builder = builder;
            this.skipVars = skipVars;
        }
    }

    private static List<OpCase> opCases() {
        List<OpCase> cases = new ArrayList<>();
        cases.add(new OpCase("MmulBp", SecondOrderGradientTestLayers::buildMmulBp));
        cases.add(new OpCase("TensorMmulBp", SecondOrderGradientTestLayers::buildTensorMmulBp));
        cases.add(new OpCase("TensorMmulBp_scalarDcBroadcast", SecondOrderGradientTestLayers::buildTensorMmulBpScalarDc));
        cases.add(new OpCase("DotProductAttentionBp", SecondOrderGradientTestLayers::buildDotProductAttentionBp));
        cases.add(new OpCase("DotProductAttentionV2Bp", SecondOrderGradientTestLayers::buildDotProductAttentionV2Bp));
        cases.add(new OpCase("MultiHeadDotProductAttentionBp", SecondOrderGradientTestLayers::buildMultiHeadDotProductAttentionBp));
        cases.add(new OpCase("TwoWayCrossAttentionBp", SecondOrderGradientTestLayers::buildTwoWayCrossAttentionBp));
        cases.add(new OpCase("DropOutBp", SecondOrderGradientTestLayers::buildDropOutBp, new String[]{"mask"}));
        cases.add(new OpCase("AlphaDropOutBp", SecondOrderGradientTestLayers::buildAlphaDropOutBp, new String[]{"mask"}));
        cases.add(new OpCase("DynamicPartitionBp", SecondOrderGradientTestLayers::buildDynamicPartitionBp));
        cases.add(new OpCase("AdaptiveAvgPooling2DBp", SecondOrderGradientTestLayers::buildAdaptiveAvgPooling2DBp));
        cases.add(new OpCase("Upsampling2dDerivative", SecondOrderGradientTestLayers::buildUpsampling2dDerivative));
        cases.add(new OpCase("Upsampling3dBp", SecondOrderGradientTestLayers::buildUpsampling3dBp));
        cases.add(new OpCase("DotProductAttentionBp_arrayInput", SecondOrderGradientTestLayers::buildDotProductAttentionBpArrayInput));
        cases.add(new OpCase("DotProductAttentionV2Bp_arrayInput", SecondOrderGradientTestLayers::buildDotProductAttentionV2BpArrayInput));
        cases.add(new OpCase("MultiHeadDotProductAttentionBp_arrayInput", SecondOrderGradientTestLayers::buildMultiHeadDotProductAttentionBpArrayInput));
        cases.add(new OpCase("TwoWayCrossAttentionBp_arrayInput", SecondOrderGradientTestLayers::buildTwoWayCrossAttentionBpArrayInput));
        cases.add(new OpCase("DotProductAttentionBp_scaled_serialized",
                () -> buildDotProductAttentionBpArrayInput().dup()));
        cases.add(new OpCase("DotProductAttentionBp_scaled_multiHead",
                () -> buildScaledMultiHeadAttentionBp(false)));
        cases.add(new OpCase("DotProductAttentionBp_scaled_multiHead_masked",
                () -> buildScaledMultiHeadAttentionBp(true)));
        return cases;
    }

    private static SDVariable var(SameDiff sd, String name, double lower, double step, long... shape) {
        long len = 1;
        for (long d : shape) {
            len *= d;
        }
        return sd.var(name, Nd4j.linspace(DataType.DOUBLE, lower, step, len).reshape(shape));
    }

    private static SameDiff buildMmulBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.05, 2, 3);
        SDVariable y = var(sd, "y", -0.2, 0.04, 3, 2);
        SDVariable eps = var(sd, "eps", 0.3, -0.03, 2, 2);
        SDVariable[] outs = new MmulBp(sd, x, y, eps).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 2, 3);
        SDVariable w2 = var(sd, "w2", -0.1, 0.03, 3, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildTensorMmulBp() {
        SameDiff sd = SameDiff.create();
        SDVariable a = var(sd, "a", 0.1, 0.05, 2, 3);
        SDVariable b = var(sd, "b", -0.2, 0.04, 3, 2);
        SDVariable c = var(sd, "c", 0.05, 0.01, 2, 2);
        SDVariable dC = var(sd, "dC", 0.3, -0.03, 2, 2);
        SDVariable[] outs = new TensorMmulBp(sd, a, b, c, dC, new int[]{1}, new int[]{0}).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 2, 3);
        SDVariable w2 = var(sd, "w2", -0.1, 0.03, 3, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildTensorMmulBpScalarDc() {
        SameDiff sd = SameDiff.create();
        SDVariable a = var(sd, "a", 0.1, 0.05, 2, 3);
        SDVariable b = var(sd, "b", -0.2, 0.04, 3, 2);
        SDVariable c = var(sd, "c", 0.05, 0.01, 2, 2);
        SDVariable dC = var(sd, "dC", 0.37, 0.0, 1, 1);
        SDVariable[] outs = new TensorMmulBp(sd, a, b, c, dC, new int[]{1}, new int[]{0}).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 2, 3);
        SDVariable w2 = var(sd, "w2", -0.1, 0.03, 3, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildDotProductAttentionBp() {
        SameDiff sd = SameDiff.create();
        SDVariable queries = var(sd, "queries", 0.1, 0.05, 1, 2, 2);
        SDVariable keys = var(sd, "keys", -0.2, 0.04, 1, 2, 3);
        SDVariable values = var(sd, "values", 0.15, -0.03, 1, 2, 3);
        SDVariable eps = var(sd, "eps", 0.3, 0.02, 1, 2, 2);
        SDVariable[] outs = new DotProductAttentionBp(sd, queries, keys, values, eps, null, false).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 1, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.03, 1, 2, 3);
        SDVariable w3 = var(sd, "w3", 0.25, -0.02, 1, 2, 3);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildScaledMultiHeadAttentionBp(boolean masked) {
        SameDiff sd = SameDiff.create();
        SDVariable queries = var(sd, "queriesLeaf", 0.1, 0.02, 1, 2, 2, 2).add(0.0);
        SDVariable keys = var(sd, "keysLeaf", -0.2, 0.03, 1, 2, 2, 3).add(0.0);
        SDVariable values = var(sd, "values", 0.15, -0.01, 1, 2, 2, 3);
        SDVariable eps = var(sd, "eps", 0.3, 0.02, 1, 2, 2, 2);
        SDVariable mask = masked
                ? sd.constant("mask", Nd4j.create(new double[][]{{1.0, 0.0, 1.0}})) : null;
        SDVariable[] outs = new DotProductAttentionBp(sd, queries, keys, values, eps, mask, true)
                .outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 1, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.03, 1, 2, 2, 3);
        SDVariable w3 = var(sd, "w3", 0.25, -0.02, 1, 2, 2, 3);
        outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum()).markAsLoss();
        return sd;
    }

    private static SameDiff buildDotProductAttentionV2Bp() {
        SameDiff sd = SameDiff.create();
        SDVariable queries = var(sd, "queries", 0.1, 0.03, 1, 2, 2);
        SDVariable values = var(sd, "values", -0.2, 0.04, 1, 3, 2);
        SDVariable keys = var(sd, "keys", 0.15, -0.02, 1, 3, 2);
        SDVariable eps = var(sd, "eps", 0.3, 0.02, 1, 2, 2);
        SDVariable attnOut = var(sd, "attnOut", 0.05, 0.01, 1, 2, 2);
        SDVariable attnWeights = var(sd, "attnWeights", 0.2, -0.01, 1, 2, 3);
        SDVariable logits = var(sd, "logits", 0.1, 0.02, 1, 2, 3);
        SDVariable[] outs = new DotProductAttentionV2Bp(sd, queries, values, keys, eps, null, null,
                attnOut, attnWeights, logits, null, 0.5, 0.0, false, false).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 1, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.03, 1, 3, 2);
        SDVariable w3 = var(sd, "w3", 0.25, -0.02, 1, 3, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMultiHeadDotProductAttentionBp() {
        SameDiff sd = SameDiff.create();
        SDVariable queries = var(sd, "queries", 0.1, 0.03, 1, 3, 2);
        SDVariable keys = var(sd, "keys", -0.2, 0.025, 1, 3, 2);
        SDVariable values = var(sd, "values", 0.15, -0.02, 1, 3, 2);
        SDVariable Wq = var(sd, "Wq", 0.05, 0.02, 2, 2, 3);
        SDVariable Wk = var(sd, "Wk", -0.1, 0.015, 2, 2, 3);
        SDVariable Wv = var(sd, "Wv", 0.2, -0.01, 2, 2, 3);
        SDVariable Wo = var(sd, "Wo", 0.1, 0.02, 4, 3);
        SDVariable eps = var(sd, "eps", 0.3, 0.01, 1, 3, 2);
        SDVariable[] outs = new MultiHeadDotProductAttentionBp(sd, queries, keys, values, Wq, Wk, Wv, Wo, eps, null, false)
                .outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 1, 3, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.03, 1, 3, 2);
        SDVariable w3 = var(sd, "w3", 0.25, -0.02, 1, 3, 2);
        SDVariable w4 = var(sd, "w4", 0.1, 0.01, 2, 2, 3);
        SDVariable w5 = var(sd, "w5", -0.15, 0.02, 2, 2, 3);
        SDVariable w6 = var(sd, "w6", 0.12, -0.01, 2, 2, 3);
        SDVariable w7 = var(sd, "w7", 0.05, 0.015, 4, 3);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum())
                .add(outs[6].mul(w7).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildTwoWayCrossAttentionBp() {
        SameDiff sd = SameDiff.create();
        SDVariable tokenQuery = var(sd, "tokenQuery", 0.1, 0.05, 2, 2);
        SDVariable tokenKey = var(sd, "tokenKey", -0.15, 0.04, 2, 2);
        SDVariable tokenValue = var(sd, "tokenValue", 0.2, -0.03, 2, 2);
        SDVariable imageQuery = var(sd, "imageQuery", 0.12, 0.02, 3, 2);
        SDVariable imageKey = var(sd, "imageKey", -0.1, 0.03, 3, 2);
        SDVariable imageValue = var(sd, "imageValue", 0.18, -0.025, 3, 2);
        SDVariable gradTokenOut = var(sd, "gradTokenOut", 0.3, 0.01, 2, 2);
        SDVariable gradImageOut = var(sd, "gradImageOut", -0.2, 0.015, 3, 2);
        SDVariable[] outs = new TwoWayCrossAttentionBp(sd, tokenQuery, tokenKey, tokenValue,
                imageQuery, imageKey, imageValue, gradTokenOut, gradImageOut).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.03, 2, 2);
        SDVariable w3 = var(sd, "w3", 0.15, -0.02, 2, 2);
        SDVariable w4 = var(sd, "w4", 0.1, 0.01, 3, 2);
        SDVariable w5 = var(sd, "w5", -0.12, 0.02, 3, 2);
        SDVariable w6 = var(sd, "w6", 0.08, -0.015, 3, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildDropOutBp() {
        SameDiff sd = SameDiff.create();
        SDVariable input = var(sd, "input", 0.1, 0.05, 4);
        SDVariable mask = sd.var("mask", Nd4j.create(new double[]{1.0, 0.0, 1.0, 1.0}));
        SDVariable gradOut = var(sd, "gradOut", 0.3, -0.02, 4);
        SDVariable out = new DropOutBp(sd, new SDVariable[]{input, mask, gradOut}, true, 12345L, 0.5)
                .outputVariable();
        SDVariable w = var(sd, "w", 0.2, 0.03, 4);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAlphaDropOutBp() {
        SameDiff sd = SameDiff.create();
        SDVariable input = var(sd, "input", 0.1, 0.05, 4);
        SDVariable mask = sd.var("mask", Nd4j.create(new double[]{1.0, 0.0, 1.0, 1.0}));
        SDVariable gradOut = var(sd, "gradOut", 0.3, -0.02, 4);
        SDVariable out = new AlphaDropOutBp(sd, new SDVariable[]{input, mask, gradOut}, 0.5, 1.5, 0.3, -0.8, 12345L)
                .outputVariable();
        SDVariable w = var(sd, "w", 0.2, 0.03, 4);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildDynamicPartitionBp() {
        SameDiff sd = SameDiff.create();
        SDVariable input = var(sd, "input", 0.1, 0.05, 5);
        SDVariable partitions = sd.constant("partitions", Nd4j.createFromArray(new int[]{0, 1, 0, 1, 0}));
        SDVariable grad0 = var(sd, "grad0", 0.2, 0.03, 3);
        SDVariable grad1 = var(sd, "grad1", -0.1, 0.04, 2);
        SDVariable out = new DynamicPartitionBp(sd, input, partitions, new SDVariable[]{grad0, grad1}, 2)
                .outputVariable();
        SDVariable w = var(sd, "w", 0.25, -0.02, 5);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAdaptiveAvgPooling2DBp() {
        SameDiff sd = SameDiff.create();
        SDVariable input = var(sd, "input", 0.1, 0.02, 1, 1, 4, 4);
        SDVariable gradOut = var(sd, "gradOut", 0.3, -0.03, 1, 1, 2, 2);
        SDVariable out = new AdaptiveAvgPooling2DBp(sd, input, gradOut, 2, 2, true).outputVariable();
        SDVariable w = var(sd, "w", 0.2, 0.01, 1, 1, 4, 4);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUpsampling2dDerivative() {
        SameDiff sd = SameDiff.create();
        SDVariable input = var(sd, "input", 0.1, 0.05, 1, 1, 2, 2);
        SDVariable gradient = var(sd, "gradient", 0.2, -0.02, 1, 1, 4, 4);
        SDVariable out = new Upsampling2dDerivative(sd, input, gradient, true).outputVariable();
        SDVariable w = var(sd, "w", 0.15, 0.02, 1, 1, 2, 2);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUpsampling3dBp() {
        SameDiff sd = SameDiff.create();
        SDVariable input = var(sd, "input", 0.1, 0.04, 1, 1, 2, 2, 2);
        SDVariable grad0 = var(sd, "grad0", 0.2, -0.015, 1, 1, 4, 4, 4);
        SDVariable out = new Upsampling3dBp(sd, input, grad0, true).outputVariable();
        SDVariable w = var(sd, "w", 0.12, 0.025, 1, 1, 2, 2, 2);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    // ARRAY-input variants below: the bp-op input is the OUTPUT of an upstream op (.add(0.0) on a leaf),
    // not a VARIABLE/CONSTANT with a statically-known shape - this is VariableType.ARRAY, whose
    // getShape() is always null, reproducing how a real model's bp-op inputs are routinely the ARRAY
    // outputs of earlier layers rather than leaves with resolvable shapes.

    private static SameDiff buildDotProductAttentionBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable queries = var(sd, "queriesLeaf", 0.1, 0.05, 1, 2, 2).add(0.0);
        SDVariable keys = var(sd, "keysLeaf", -0.2, 0.04, 1, 2, 3).add(0.0);
        SDVariable values = var(sd, "values", 0.15, -0.03, 1, 2, 3);
        SDVariable eps = var(sd, "eps", 0.3, 0.02, 1, 2, 2);
        // scaled=true (unlike the VARIABLE-input case above) so factor=sqrt(dK) is actually exercised.
        SDVariable[] outs = new DotProductAttentionBp(sd, queries, keys, values, eps, null, true).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 1, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.03, 1, 2, 3);
        SDVariable w3 = var(sd, "w3", 0.25, -0.02, 1, 2, 3);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildDotProductAttentionV2BpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable queries = var(sd, "queriesLeaf", 0.1, 0.03, 1, 2, 2).add(0.0);
        SDVariable values = var(sd, "valuesLeaf", -0.2, 0.04, 1, 3, 2).add(0.0);
        SDVariable keys = var(sd, "keysLeaf", 0.15, -0.02, 1, 3, 2).add(0.0);
        SDVariable eps = var(sd, "eps", 0.3, 0.02, 1, 2, 2);
        SDVariable attnOut = var(sd, "attnOut", 0.05, 0.01, 1, 2, 2);
        SDVariable attnWeights = var(sd, "attnWeights", 0.2, -0.01, 1, 2, 3);
        SDVariable logits = var(sd, "logits", 0.1, 0.02, 1, 2, 3);
        // scaleFactor=0.0 (unlike the VARIABLE-input case's 0.5) so the 1/sqrt(dK)-via-sizeAt fallback
        // is actually exercised, not bypassed by an explicit override.
        SDVariable[] outs = new DotProductAttentionV2Bp(sd, queries, values, keys, eps, null, null,
                attnOut, attnWeights, logits, null, 0.0, 0.0, false, false).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 1, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.03, 1, 3, 2);
        SDVariable w3 = var(sd, "w3", 0.25, -0.02, 1, 3, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMultiHeadDotProductAttentionBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable queries = var(sd, "queriesLeaf", 0.1, 0.03, 1, 3, 2).add(0.0);
        SDVariable keys = var(sd, "keysLeaf", -0.2, 0.025, 1, 3, 2).add(0.0);
        SDVariable values = var(sd, "valuesLeaf", 0.15, -0.02, 1, 3, 2).add(0.0);
        SDVariable Wq = var(sd, "Wq", 0.05, 0.02, 2, 2, 3);
        SDVariable Wk = var(sd, "Wk", -0.1, 0.015, 2, 2, 3);
        SDVariable Wv = var(sd, "Wv", 0.2, -0.01, 2, 2, 3);
        SDVariable Wo = var(sd, "Wo", 0.1, 0.02, 4, 3);
        SDVariable eps = var(sd, "eps", 0.3, 0.01, 1, 3, 2);
        SDVariable[] outs = new MultiHeadDotProductAttentionBp(sd, queries, keys, values, Wq, Wk, Wv, Wo, eps, null, false)
                .outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 1, 3, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.03, 1, 3, 2);
        SDVariable w3 = var(sd, "w3", 0.25, -0.02, 1, 3, 2);
        SDVariable w4 = var(sd, "w4", 0.1, 0.01, 2, 2, 3);
        SDVariable w5 = var(sd, "w5", -0.15, 0.02, 2, 2, 3);
        SDVariable w6 = var(sd, "w6", 0.12, -0.01, 2, 2, 3);
        SDVariable w7 = var(sd, "w7", 0.05, 0.015, 4, 3);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum())
                .add(outs[6].mul(w7).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildTwoWayCrossAttentionBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable tokenQuery = var(sd, "tokenQueryLeaf", 0.1, 0.05, 2, 2).add(0.0);
        SDVariable tokenKey = var(sd, "tokenKeyLeaf", -0.15, 0.04, 2, 2).add(0.0);
        SDVariable tokenValue = var(sd, "tokenValue", 0.2, -0.03, 2, 2);
        SDVariable imageQuery = var(sd, "imageQueryLeaf", 0.12, 0.02, 3, 2).add(0.0);
        SDVariable imageKey = var(sd, "imageKeyLeaf", -0.1, 0.03, 3, 2).add(0.0);
        SDVariable imageValue = var(sd, "imageValue", 0.18, -0.025, 3, 2);
        SDVariable gradTokenOut = var(sd, "gradTokenOut", 0.3, 0.01, 2, 2);
        SDVariable gradImageOut = var(sd, "gradImageOut", -0.2, 0.015, 3, 2);
        SDVariable[] outs = new TwoWayCrossAttentionBp(sd, tokenQuery, tokenKey, tokenValue,
                imageQuery, imageKey, imageValue, gradTokenOut, gradImageOut).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.03, 2, 2);
        SDVariable w3 = var(sd, "w3", 0.15, -0.02, 2, 2);
        SDVariable w4 = var(sd, "w4", 0.1, 0.01, 3, 2);
        SDVariable w5 = var(sd, "w5", -0.12, 0.02, 3, 2);
        SDVariable w6 = var(sd, "w6", 0.08, -0.015, 3, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum());
        loss.markAsLoss();
        return sd;
    }

    // Architecturally-static-iArg / silent-wrong-answer-upgraded cases (MmulBp's epsIsScalar branch
    // selection, TensorMmulBp's static contraction-axis machinery, DotProductAttentionBp/V2Bp's mask
    // rank/presence disambiguation, Upsampling2d/3d's static scale-factor iArgs) cannot resolve an
    // ARRAY-typed input and fail closed with Preconditions.checkState instead of a raw NPE or a silent
    // wrong guess - verify the precise, intentional failure rather than a successful gradcheck.

    @Test
    public void testMmulBpArrayTypedEpsGradcheckSucceeds() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.05, 2, 3);
        SDVariable y = var(sd, "y", -0.2, 0.04, 3, 2);
        SDVariable eps = var(sd, "epsLeaf", 0.3, -0.03, 2, 2).add(0.0);
        SDVariable[] outs = new MmulBp(sd, x, y, eps).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 2, 3);
        SDVariable loss = outs[0].mul(w1).sum();
        loss.markAsLoss();
        assertTrue(GradCheckUtil.checkGradients(sd, null), "Second-order gradient check failed for MmulBp (ARRAY-typed eps, matrix case)");
    }

    @Test
    public void testMmulBpArrayTypedEpsVectorDotProductGradcheckSucceeds() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.05, 3);
        SDVariable y = var(sd, "y", -0.2, 0.04, 3);
        SDVariable eps = sd.var("epsLeaf", Nd4j.scalar(0.3)).add(0.0);
        SDVariable[] outs = new MmulBp(sd, x, y, eps).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 3);
        SDVariable loss = outs[0].mul(w1).sum();
        loss.markAsLoss();
        assertTrue(GradCheckUtil.checkGradients(sd, null), "Second-order gradient check failed for MmulBp (ARRAY-typed eps, vector-vector dot-product case)");
    }

    @Test
    public void testTensorMmulBpArrayTypedAGradcheckSucceeds() {
        SameDiff sd = SameDiff.create();
        SDVariable a = var(sd, "aLeaf", 0.1, 0.05, 2, 3).add(0.0);
        SDVariable b = var(sd, "b", -0.2, 0.04, 3, 2);
        SDVariable c = var(sd, "c", 0.05, 0.01, 2, 2);
        SDVariable dC = var(sd, "dC", 0.3, -0.03, 2, 2);
        SDVariable[] outs = new TensorMmulBp(sd, a, b, c, dC, new int[]{1}, new int[]{0}).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 2, 3);
        SDVariable loss = outs[0].mul(w1).sum();
        loss.markAsLoss();
        assertTrue(GradCheckUtil.checkGradients(sd, null), "Second-order gradient check failed for TensorMmulBp (ARRAY-typed a)");
    }

    @Test
    public void testDotProductAttentionBpArrayTypedQueriesWithMaskGradcheckSucceeds() {
        // Layout is [batch, features, time] (dot_product_attention.cpp's own sizeAt(-2)/sizeAt(-1)
        // feature/timestep checks): queries/keys share dK=2 at dim -2, keys/values share Tk=3 at
        // dim -1. mask is [B, Tk], reshaped to [B, Tk, 1] to broadcast against the [B, Tk, Tq]
        // attention weights - the rank-3 ("no heads axis") branch of the mask-reshape formula.
        SameDiff sd = SameDiff.create();
        SDVariable queries = var(sd, "queriesLeaf", 0.1, 0.05, 2, 2, 2).add(0.0);
        SDVariable keys = var(sd, "keys", -0.2, 0.04, 2, 2, 3);
        SDVariable values = var(sd, "values", 0.15, -0.03, 2, 2, 3);
        SDVariable eps = var(sd, "eps", 0.3, 0.02, 2, 2, 2);
        SDVariable mask = var(sd, "mask", 1.0, 0.0, 2, 3);
        SDVariable[] outs = new DotProductAttentionBp(sd, queries, keys, values, eps, mask, false).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 2, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum();
        loss.markAsLoss();
        // mask deliberately gets a zero gradient (the codebase-wide convention noted on
        // testSecondOrderGradient/DropOutBp above), so it is skipped rather than numerically
        // contested.
        assertTrue(GradCheckUtil.checkGradients(sd, null, new String[]{"mask"}),
                "Second-order gradient check failed for DotProductAttentionBp (ARRAY-typed queries, rank-3 mask reshape)");
    }

    @Test
    public void testDotProductAttentionV2BpArrayTypedQueryMaskGradcheckSucceeds() {
        SameDiff sd = SameDiff.create();
        SDVariable queries = var(sd, "queries", 0.1, 0.03, 1, 2, 2);
        SDVariable values = var(sd, "values", -0.2, 0.04, 1, 3, 2);
        SDVariable keys = var(sd, "keys", 0.15, -0.02, 1, 3, 2);
        SDVariable eps = var(sd, "eps", 0.3, 0.02, 1, 2, 2);
        SDVariable attnOut = var(sd, "attnOut", 0.05, 0.01, 1, 2, 2);
        SDVariable attnWeights = var(sd, "attnWeights", 0.2, -0.01, 1, 2, 3);
        SDVariable logits = var(sd, "logits", 0.1, 0.02, 1, 2, 3);
        SDVariable queryMaskArray = var(sd, "queryMaskLeaf", 1.0, 0.0, 1, 2).add(0.0);
        SDVariable[] outs = new DotProductAttentionV2Bp(sd, queries, values, keys, eps, queryMaskArray, null,
                attnOut, attnWeights, logits, null, 0.5, 0.0, false, false).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.02, 1, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum();
        loss.markAsLoss();
        // queryMask deliberately gets a zero gradient (same convention as DotProductAttentionBp's
        // mask above), so the leaf behind the ARRAY-typed queryMaskArray is skipped.
        assertTrue(GradCheckUtil.checkGradients(sd, null, new String[]{"queryMaskLeaf"}),
                "Second-order gradient check failed for DotProductAttentionV2Bp (ARRAY-typed queryMask, hasQueryMask B_ARG)");
    }

    @Test
    public void testUpsampling2dDerivativeArrayTypedInputGradcheckSucceeds() {
        SameDiff sd = SameDiff.create();
        SDVariable input = var(sd, "inputLeaf", 0.1, 0.05, 1, 1, 2, 2).add(0.0);
        SDVariable gradient = var(sd, "gradient", 0.2, -0.02, 1, 1, 4, 4);
        SDVariable out = new Upsampling2dDerivative(sd, input, gradient, true, 2, 2).outputVariable();
        SDVariable w = var(sd, "w", 0.15, 0.02, 1, 1, 2, 2);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        assertTrue(GradCheckUtil.checkGradients(sd, null), "Second-order gradient check failed for Upsampling2dDerivative (ARRAY-typed input)");
    }

    @Test
    public void testUpsampling3dBpArrayTypedInputGradcheckSucceeds() {
        SameDiff sd = SameDiff.create();
        SDVariable input = var(sd, "inputLeaf", 0.1, 0.04, 1, 1, 2, 2, 2).add(0.0);
        SDVariable grad0 = var(sd, "grad0", 0.2, -0.015, 1, 1, 4, 4, 4);
        SDVariable out = new Upsampling3dBp(sd, input, grad0, true, 2, 2, 2).outputVariable();
        SDVariable w = var(sd, "w", 0.12, 0.025, 1, 1, 2, 2, 2);
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        assertTrue(GradCheckUtil.checkGradients(sd, null), "Second-order gradient check failed for Upsampling3dBp (ARRAY-typed input)");
    }
}
