/*
 * ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 * *****************************************************************************
 */

package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FlashAttentionBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GroupedQueryAttentionBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Strict DOUBLE second-order checks for the two native attention backward ops. The numerical
 * side finite-differences the scalar loss through the native backward op; the analytic side
 * differentiates that op through its SameDiff doDiff implementation. ARRAY-typed inputs force
 * doDiff to construct shapes from graph dimensions rather than known SDVariable shapes.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class AttentionSecondOrderGradientContractTest extends BaseNd4jTestWithBackends {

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

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("attentionCases")
    public void testSecondOrderMatchesNativeFiniteDifferences(Nd4jBackend backend, String caseName,
                                                              AttentionCase attentionCase) {
        SameDiff sd = buildGraph(attentionCase);
        assertTrue(GradCheckUtil.checkGradients(sd, null),
                "Second-order attention gradient mismatch for " + caseName + " on " + backend);
    }

    private static Stream<Arguments> attentionCases() {
        List<AttentionCase> cases = Arrays.asList(
                new AttentionCase("flash_causal_kv_longer_value_dim_larger", true, true, 0.65,
                        1, 2, 3, 2, 3),
                new AttentionCase("flash_causal_query_longer_value_dim_smaller", true, true, 0.0,
                        2, 3, 2, 3, 2),
                new AttentionCase("flash_noncausal_rectangular_auto_scale", true, false, 0.0,
                        1, 2, 3, 2, 3),
                new AttentionCase("grouped_causal_kv_longer_value_dim_smaller", false, true, 0.0,
                        2, 2, 3, 3, 2),
                new AttentionCase("grouped_causal_query_longer_value_dim_larger", false, true, 0.55,
                        1, 3, 2, 2, 3),
                new AttentionCase("grouped_noncausal_rectangular_explicit_scale", false, false, 0.4,
                        1, 3, 2, 3, 2));
        return BACKENDS.stream().flatMap(backend -> cases.stream()
                .map(c -> Arguments.of(backend, c.name, c)));
    }

    private static SameDiff buildGraph(AttentionCase c) {
        SameDiff sd = SameDiff.create();
        SDVariable query = arrayInput(sd, "query", 101, c.batch, c.seqQ, c.numHeads, c.headDim);
        SDVariable key = arrayInput(sd, "key", 102, c.batch, c.seqKV, c.numKvHeads, c.headDim);
        SDVariable value = arrayInput(sd, "value", 103, c.batch, c.seqKV, c.numKvHeads, c.valueDim);
        SDVariable gradOutput = arrayInput(sd, "gradOutput", 104, c.batch, c.seqQ, c.numHeads, c.valueDim);

        SDVariable[] outputs;
        if (c.flash) {
            outputs = new FlashAttentionBp(sd, query, key, value, gradOutput, c.causal, c.scale)
                    .outputVariables();
        } else {
            outputs = new GroupedQueryAttentionBp(sd, query, key, value, gradOutput,
                    c.numHeads, c.numKvHeads, c.causal, c.scale).outputVariables();
        }

        SDVariable loss = null;
        for (int i = 0; i < outputs.length; i++) {
            SDVariable positions = sd.range(sd.constant(0.0), sd.size(outputs[i]).castTo(DataType.DOUBLE),
                    sd.constant(1.0), DataType.DOUBLE);
            SDVariable weights = positions.mul(0.013 + 0.007 * i).add(0.19 + 0.03 * i)
                    .reshape(sd.shape(outputs[i]));
            SDVariable term = outputs[i].mul(weights).sum();
            loss = loss == null ? term : loss.add(term);
        }
        loss.markAsLoss();
        return sd;
    }

    private static SDVariable arrayInput(SameDiff sd, String name, long seed, long... shape) {
        SDVariable variable = sd.var(name, values(seed, shape));
        return sd.reshape(variable, shape);
    }

    private static INDArray values(long seed, long... shape) {
        long length = 1;
        for (long dimension : shape) {
            length *= dimension;
        }
        double[] data = new double[(int) length];
        Random random = new Random(seed);
        for (int i = 0; i < data.length; i++) {
            double magnitude = 0.12 + random.nextDouble() * 0.38;
            data[i] = random.nextBoolean() ? magnitude : -magnitude;
        }
        return Nd4j.create(data, shape);
    }

    private static final class AttentionCase {
        final String name;
        final boolean flash;
        final boolean causal;
        final double scale;
        final long batch;
        final long seqQ;
        final long seqKV;
        final int numHeads = 4;
        final int numKvHeads = 2;
        final long headDim;
        final long valueDim;

        AttentionCase(String name, boolean flash, boolean causal, double scale, long batch, long seqQ,
                      long seqKV, long headDim, long valueDim) {
            this.name = name;
            this.flash = flash;
            this.causal = causal;
            this.scale = scale;
            this.batch = batch;
            this.seqQ = seqQ;
            this.seqKV = seqKV;
            this.headDim = headDim;
            this.valueDim = valueDim;
        }
    }
}
