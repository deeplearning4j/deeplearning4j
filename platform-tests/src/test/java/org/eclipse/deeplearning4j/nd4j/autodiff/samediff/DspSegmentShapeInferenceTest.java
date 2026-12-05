/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Collections;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Branches of a norm adjoint join across reductions and a metadata-only size producer. */
@Tag("dsp")
class DspSegmentShapeInferenceTest {
    private static final double EPSILON = 1e-5;

    static Stream<Arguments> cases() {
        return Stream.of(Arguments.of(DataType.FLOAT, 'c'), Arguments.of(DataType.FLOAT, 'f'),
                Arguments.of(DataType.DOUBLE, 'c'), Arguments.of(DataType.DOUBLE, 'f'));
    }

    @ParameterizedTest(name = "{0}_{1}")
    @MethodSource("cases")
    void normAdjointBranchesDescribeBeforeExecution(DataType type, char order) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff graph = SameDiff.create();
             INDArray x = input(new double[][]{{0.4, -0.8, 1.2}, {0.7, 1.1, -0.3}}, type, order);
             INDArray dy = input(new double[][]{{0.3, -0.2, 0.6}, {-0.5, 0.9, 0.2}}, type, order);
             INDArray dz = input(new double[][]{{0.8, 0.1, -0.4}, {0.2, -0.7, 0.5}}, type, order)) {
            SDVariable xVar = graph.placeHolder("x", type, 2, 3);
            SDVariable dyVar = graph.placeHolder("dy", type, 2, 3);
            SDVariable dzVar = graph.placeHolder("dz", type, 2, 3);
            // Only the adjoint subgraph is requested: the original bp is not executed.
            SDVariable out = new RmsNormBp(graph, xVar, dyVar, EPSILON)
                    .doDiff(Collections.singletonList(dzVar)).get(0).rename("out");
            Map<String, INDArray> inputs = Map.of("x", x, "dy", dy, "dz", dz);
            for (int call = 0; call < 12; ++call) {
                x.addi(0.01);
                try (INDArray expected = eagerAdjoint(x, dy, dz)) {
                    INDArray actual = graph.output(inputs, out.name()).get(out.name());
                    assertArrayEquals(x.shape(), actual.shape());
                    assertEquals(type, actual.dataType());
                    assertTrue(expected.equalsWithEps(actual, type == DataType.DOUBLE ? 1e-9 : 2e-5),
                            "norm adjoint call=" + call + " type=" + type + " order=" + order);
                }
            }
            DspPlanAssertions.assertPhaseReached(graph, PlanPhase.SHAPES_FROZEN);
            DspPlanAssertions.assertNoSegmentFailures(graph);
            DspPlanAssertions.assertNoFallbacks(graph);
        }
    }

    private static INDArray input(double[][] values, DataType type, char order) {
        try (INDArray source = Nd4j.createFromArray(values)) {
            if (source.dataType() == type) return source.dup(order);
            try (INDArray converted = source.castTo(type)) {
                return converted.dup(order);
            }
        }
    }

    private static INDArray eagerAdjoint(INDArray x, INDArray dy, INDArray dz) {
        try (INDArray xx = x.mul(x);
             INDArray mean = xx.mean(true, -1);
             INDArray r = Transforms.pow(mean.addi(EPSILON), -0.5, true);
             INDArray r2 = r.mul(r);
             INDArray r3 = r2.mul(r);
             INDArray xy = x.mul(dy);
             INDArray zy = dz.mul(dy);
             INDArray zx = dz.mul(x);
             INDArray dot = xy.sum(true, -1);
             INDArray dotZY = zy.sum(true, -1);
             INDArray dotZX = zx.sum(true, -1);
             INDArray first = r2.mul(dot);
             INDArray dotTimesDz = dot.mul(dz);
             INDArray dotZXTimesDy = dotZX.mul(dy);
             INDArray bracket = x.mul(first.muli(dotZX).muli(3.0 / x.size(1)).subi(dotZY))) {
            bracket.subi(dotTimesDz).subi(dotZXTimesDy);
            return bracket.muli(r3).divi(x.size(1)).dup();
        }
    }
}
