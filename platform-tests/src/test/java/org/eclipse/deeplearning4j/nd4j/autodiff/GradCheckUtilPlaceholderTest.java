/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseBroadcastOp;
import org.nd4j.linalg.api.ops.BaseBroadcastBoolOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAMax;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAMin;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAddOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastCopyOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastDivOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMax;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMin;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMulOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastRDivOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastRSubOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastSubOp;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastEqualTo;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastGreaterThan;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastGreaterThanOrEqual;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastLessThan;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastLessThanOrEqual;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastNotEqual;
import org.nd4j.linalg.api.ops.impl.image.AffineGrid;
import org.nd4j.linalg.api.ops.impl.reduce.SufficientStatistics;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ReverseV2;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class GradCheckUtilPlaceholderTest extends BaseNd4jTestWithBackends {
    private DataType initialType;

    @BeforeEach
    public void useDoublePrecision() {
        initialType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    public void restorePrecision() {
        Nd4j.setDataType(initialType);
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void testPlaceholderAndVariableFirstAndSecondOrder(Nd4jBackend backend) {
        for (boolean secondOrder : new boolean[]{false, true}) {
            for (int rows : new int[]{1, 3}) {
                SameDiff sd = SameDiff.create();
                SDVariable input = sd.placeHolder("input", DataType.DOUBLE, -1, 2);
                INDArray weights = Nd4j.createFromArray(0.7, -1.1);
                SDVariable weight = sd.var("weight", weights);
                SDVariable product = sd.math().tanh(input).mul(weight);
                sd.setLossVariables(product.mul(product).mul(product).sum());
                INDArray values = Nd4j.linspace(0.2, 0.8, rows * 2, DataType.DOUBLE).reshape(rows, 2);
                INDArray expectedValues = values.dup();
                INDArray expectedWeights = weights.dup();
                Map<String, INDArray> feeds = Collections.singletonMap("input", values);
                // An associated placeholder value is not the value supplied for this check.
                sd.associateArrayWithVariable(Nd4j.valueArrayOf(new long[]{rows, 2}, 3.0, DataType.DOUBLE), input);
                SameDiff checked = sd;
                if (secondOrder) {
                    sd.createGradFunction("input", "weight");
                    SDVariable firstDerivative = sd.grad("input");
                    checked = sd.getFunction("grad");
                    checked.setLossVariables(firstDerivative.sum());
                }
                assertTrue(GradCheckUtil.checkGradients(checked, feeds),
                        "rows=" + rows + ", secondOrder=" + secondOrder);
                assertEquals(expectedValues, values, "Placeholder perturbations must be restored");
                assertEquals(expectedWeights, checked.getVariablesArrays().getArray("weight"),
                        "Variable perturbations must be restored");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void testActivationAndSubsetChecksUseFeeds(Nd4jBackend backend) {
        for (GradCheckUtil.Subset subset : GradCheckUtil.Subset.values()) {
            SameDiff sd = SameDiff.create();
            SDVariable input = sd.placeHolder("input", DataType.DOUBLE, -1);
            SDVariable activation = sd.math().tanh(input);
            sd.setLossVariables(activation.mul(activation).sum());
            Map<String, INDArray> feeds = Collections.singletonMap("input", Nd4j.createFromArray(0.2, -0.3, 0.7));
            assertTrue(GradCheckUtil.checkGradients(sd, feeds, 1e-5, 1e-5, 1e-6,
                    false, false, false, false, null, null, 2, subset));
            assertTrue(GradCheckUtil.checkActivationGradients(GradCheckUtil.ActGradConfig.builder()
                    .sd(sd).placeholderValues(feeds).activationGradsToCheck(Collections.singletonList(activation.name()))
                    .maxPerParam(2).subset(subset).build()));
        }
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void testDynamicReductionAndReverseInputs(Nd4jBackend backend) {
        for (boolean secondOrder : new boolean[]{false, true}) {
            SameDiff sd = SameDiff.create();
            SDVariable input = sd.placeHolder("input", DataType.DOUBLE, -1, -1);
            SDVariable axes = sd.placeHolder("axes", DataType.INT64, -1);
            SDVariable reversed = new ReverseV2(sd, input, axes).outputVariable();
            SDVariable[] statistics = new SufficientStatistics(sd, reversed, axes, null).outputVariables();
            sd.setLossVariables(statistics[1].sum().add(statistics[2].sum().mul(0.7)));
            SameDiff checked = sd;
            if (secondOrder) {
                sd.createGradFunction("input");
                SDVariable firstDerivative = sd.grad("input");
                checked = sd.getFunction("grad");
                checked.setLossVariables(firstDerivative.sum());
            }
            for (long axis : new long[]{0, -1}) {
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("input", Nd4j.createFromArray(0.2, -0.4, 0.7, 0.9).reshape(2, 2));
                feeds.put("axes", Nd4j.createFromArray(axis));
                assertTrue(GradCheckUtil.checkGradients(checked, feeds));
            }
        }
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void testAffineGridRuntimeSize(Nd4jBackend backend) {
        for (boolean alignCorners : new boolean[]{false, true}) {
            for (int dimensions : new int[]{2, 3}) {
                SameDiff sd = SameDiff.create();
                SDVariable theta = sd.placeHolder("theta", DataType.DOUBLE, -1, dimensions, dimensions + 1);
                SDVariable size = sd.placeHolder("size", DataType.INT64, dimensions + 2);
                SDVariable grid = new AffineGrid(sd, theta, size, alignCorners).outputVariable();
                sd.setLossVariables(grid.mul(grid).sum());
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("theta", Nd4j.linspace(0.1, 0.6, dimensions * (dimensions + 1), DataType.DOUBLE)
                        .reshape(1, dimensions, dimensions + 1));
                feeds.put("size", Nd4j.createFromArray(dimensions == 2 ? new long[]{1, 1, 2, 3}
                        : new long[]{1, 1, 2, 2, 3}));
                assertTrue(GradCheckUtil.checkGradients(sd, feeds));
            }
        }
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void testMissingPlaceholderValueIsReported(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.DOUBLE, -1);
        sd.setLossVariables(input.mul(input).sum());
        IllegalStateException error = assertThrows(IllegalStateException.class,
                () -> GradCheckUtil.checkGradients(sd, Collections.emptyMap()));
        assertTrue(error.getMessage().contains("input"));
        assertTrue(error.getMessage().contains("PLACEHOLDER"));
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void testBroadcastDtypes(Nd4jBackend backend) {
        BaseBroadcastOp[] ops = {new BroadcastAddOp(), new BroadcastCopyOp(), new BroadcastMulOp(),
                new BroadcastDivOp(), new BroadcastRDivOp(), new BroadcastSubOp(), new BroadcastRSubOp(),
                new BroadcastMax(), new BroadcastMin(), new BroadcastAMax(), new BroadcastAMin()};
        for (BaseBroadcastOp op : ops) {
            assertEquals(Collections.singletonList(DataType.DOUBLE),
                    op.calculateOutputDataTypes(Arrays.asList(DataType.DOUBLE, DataType.DOUBLE)), op.opName());
            assertEquals(Collections.singletonList(DataType.DOUBLE),
                    op.calculateOutputDataTypes(Arrays.asList(DataType.FLOAT, DataType.DOUBLE)), op.opName());
            assertThrows(IllegalStateException.class,
                    () -> op.calculateOutputDataTypes(Collections.singletonList(DataType.DOUBLE)), op.opName());
        }
        BaseBroadcastBoolOp[] booleanOps = {new BroadcastEqualTo(), new BroadcastNotEqual(),
                new BroadcastGreaterThan(), new BroadcastGreaterThanOrEqual(),
                new BroadcastLessThan(), new BroadcastLessThanOrEqual()};
        for (BaseBroadcastBoolOp op : booleanOps) {
            assertEquals(Collections.singletonList(DataType.BOOL),
                    op.calculateOutputDataTypes(Arrays.asList(DataType.DOUBLE, DataType.DOUBLE)), op.opName());
            assertThrows(IllegalStateException.class,
                    () -> op.calculateOutputDataTypes(Arrays.asList(DataType.FLOAT, DataType.DOUBLE)), op.opName());
        }
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, -1, 2);
        SDVariable y = sd.placeHolder("y", DataType.DOUBLE, 2);
        assertEquals(DataType.DOUBLE, new BroadcastMulOp(sd, x, y, new long[]{1}).outputVariable().dataType());
    }
}
