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
import org.nd4j.linalg.api.ops.impl.scalar.PowDerivative;
import org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinearDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CenterAndSharpenBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.EmaUpdateBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELUBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SquaredReLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.CubeBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.CubeDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.EluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardSigmoidBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardSigmoidDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardTanhBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardTanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.LogSoftMaxDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.PReluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.RationalTanhBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.RationalTanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.RectifiedTanhBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.RectifiedTanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.Relu6Derivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SELUDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SeluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SigmoidDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftPlusBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftSignBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftSignDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftmaxBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.TanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.ThresholdReluBp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.AddBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.DivBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.FloorDivBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.FloorModBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.MergeAddBp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.ModBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.MulBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.RDivBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.RSubBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.SquaredDifferenceBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.SubBpOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;
import java.util.function.BiFunction;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Second-order gradient checks for every backward (Bp/Derivative) op whose {@code doDiff} was
 * implemented for grad-of-grad support. For each op, builds {@code loss = sum(bpOp(x, eps) * w)}
 * (or the multi-output equivalent) and verifies the analytic {@code doDiff} against
 * GradCheckUtil's numerical second derivative. Input values are fixed and chosen to stay clear of
 * every op's non-smooth kink points (0, +/-1, +/-2.5, 6) so numerical finite differences never
 * straddle a kink. Each case is independently runnable via its own {@code @MethodSource} row.
 */
public class SecondOrderGradientTestActivations extends BaseNd4jTestWithBackends {

    private static final double[] X = {0.4, -0.6, 0.8, -0.3};
    private static final double[] Y = {0.7, 1.3, -0.6, 2.1};
    private static final double[] G = {0.5, 0.7, -0.4, 0.6};
    private static final double[] W = {0.3, 0.9, -0.5, 0.2};
    private static final double[] ALPHA_TENSOR = {0.25, 0.15, 0.35, 0.45};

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

        // 1 input, 1 output: unary derivative ops (f'(x) or f''(x) directly).
        cases.add(new OpCase("CubeDerivative", () -> build1In1Out((sd, x) -> new CubeDerivative(sd, x, false).outputVariable())));
        cases.add(new OpCase("HardSigmoidDerivative", () -> build1In1Out((sd, x) -> new HardSigmoidDerivative(sd, x, false).outputVariable())));
        cases.add(new OpCase("HardTanhDerivative", () -> build1In1Out((sd, x) -> new HardTanhDerivative(sd, x, false).outputVariable())));
        cases.add(new OpCase("RectifiedTanhDerivative", () -> build1In1Out((sd, x) -> new RectifiedTanhDerivative(sd, x, false).outputVariable())));
        cases.add(new OpCase("SELUDerivative", () -> build1In1Out((sd, x) -> new SELUDerivative(sd, x, false).outputVariable())));
        cases.add(new OpCase("RationalTanhDerivative", () -> build1In1Out((sd, x) -> new RationalTanhDerivative(sd, x, false).outputVariable())));
        cases.add(new OpCase("LeakyReLUDerivative", () -> build1In1Out((sd, x) -> new LeakyReLUDerivative(sd, x, 0.2).outputVariable())));
        cases.add(new OpCase("PowDerivative", () -> build1In1Out((sd, x) -> new PowDerivative(sd, x, false, 3.0).outputVariable())));
        cases.add(new OpCase("SoftSignDerivative", () -> build1In1Out((sd, x) -> new SoftSignDerivative(sd, x).outputVariable())));

        // 2 inputs (x, gradient), 1 output: the bulk of the activation Bp family.
        cases.add(new OpCase("EluBp", () -> build2In1Out((sd, x, g) -> new EluBp(sd, x, g, 1.0).outputVariable())));
        cases.add(new OpCase("HardSigmoidBp", () -> build2In1Out((sd, x, g) -> new HardSigmoidBp(sd, x, g).outputVariable())));
        cases.add(new OpCase("HardTanhBp", () -> build2In1Out((sd, x, g) -> new HardTanhBp(sd, x, g).outputVariable())));
        cases.add(new OpCase("RectifiedTanhBp", () -> build2In1Out((sd, x, g) -> new RectifiedTanhBp(sd, x, g).outputVariable())));
        cases.add(new OpCase("SeluBp", () -> build2In1Out((sd, x, g) -> new SeluBp(sd, x, g).outputVariable())));
        cases.add(new OpCase("SoftPlusBp", () -> build2In1Out((sd, x, g) -> new SoftPlusBp(sd, x, g).outputVariable())));
        cases.add(new OpCase("SoftSignBp", () -> build2In1Out((sd, x, g) -> new SoftSignBp(sd, x, g).outputVariable())));
        cases.add(new OpCase("LeakyReLUBp", () -> build2In1Out((sd, x, g) -> new LeakyReLUBp(sd, x, g, 0.2).outputVariable())));
        cases.add(new OpCase("Relu6Derivative", () -> build2In1Out((sd, x, g) -> new Relu6Derivative(sd, x, g).outputVariable())));
        cases.add(new OpCase("ThresholdReluBp", () -> build2In1Out((sd, x, g) -> new ThresholdReluBp(sd, x, g, 0.0).outputVariable())));
        cases.add(new OpCase("TanhDerivative", () -> build2In1Out((sd, x, g) -> new TanhDerivative(sd, x, g).outputVariable())));
        cases.add(new OpCase("SigmoidDerivative", () -> build2In1Out((sd, x, g) -> new SigmoidDerivative(sd, x, g).outputVariable())));
        cases.add(new OpCase("RationalTanhBp", () -> build2In1Out((sd, x, g) -> new RationalTanhBp(sd, x, g).outputVariable())));
        cases.add(new OpCase("RectifiedLinearDerivative", () -> build2In1Out((sd, x, g) -> new RectifiedLinearDerivative(sd, x, g).outputVariable())));
        cases.add(new OpCase("CubeBp", () -> build2In1Out((sd, x, g) -> new CubeBp(sd, x, g).outputVariable())));
        cases.add(new OpCase("SquaredReLUBp", () -> build2In1Out((sd, x, g) -> new SquaredReLUBp(sd, x, g).outputVariable())));
        cases.add(new OpCase("FusedGELUBp", () -> build2In1Out((sd, x, g) -> new FusedGELUBp(sd, x, g).outputVariable())));

        // 3 inputs, 2 outputs: pairwise arithmetic Bp ops plus the custom multi-output Bp ops.
        cases.add(new OpCase("AddBpOp", () -> build3In2Out((sd, x, y, z) -> new AddBpOp(sd, x, y, z).outputs())));
        cases.add(new OpCase("SubBpOp", () -> build3In2Out((sd, x, y, z) -> new SubBpOp(sd, x, y, z).outputs())));
        cases.add(new OpCase("RSubBpOp", () -> build3In2Out((sd, x, y, z) -> new RSubBpOp(sd, x, y, z).outputs())));
        cases.add(new OpCase("MulBpOp", () -> build3In2Out((sd, x, y, z) -> new MulBpOp(sd, x, y, z).outputs())));
        cases.add(new OpCase("DivBpOp", () -> build3In2Out((sd, x, y, z) -> new DivBpOp(sd, x, y, z).outputs())));
        cases.add(new OpCase("RDivBpOp", () -> build3In2Out((sd, x, y, z) -> new RDivBpOp(sd, x, y, z).outputs())));
        cases.add(new OpCase("ModBpOp", () -> build3In2Out((sd, x, y, z) -> new ModBpOp(sd, x, y, z).outputs())));
        cases.add(new OpCase("FloorDivBpOp", () -> build3In2Out((sd, x, y, z) -> new FloorDivBpOp(sd, x, y, z).outputs())));
        cases.add(new OpCase("FloorModBpOp", () -> build3In2Out((sd, x, y, z) -> new FloorModBpOp(sd, x, y, z).outputs())));
        cases.add(new OpCase("SquaredDifferenceBpOp", () -> build3In2Out((sd, x, y, z) -> new SquaredDifferenceBpOp(sd, new SDVariable[]{x, y, z}).outputs())));
        cases.add(new OpCase("SwishMulBp", () -> build3In2Out((sd, x, y, z) -> new SwishMulBp(sd, x, y, z).outputs())));
        cases.add(new OpCase("EmaUpdateBp", () -> build3In2Out((sd, x, y, z) -> new EmaUpdateBp(sd, x, y, z, 0.9).outputs())));
        cases.add(new OpCase("MergeAddBp", () -> build3In2Out((sd, x, y, z) -> new MergeAddBp(sd, new SDVariable[]{x, y}, z).outputs())));
        cases.add(new OpCase("PReluBp", () -> build3In2Out((sd, x, y, z) -> new PReluBp(sd, x, y, z).outputs())));

        // 3 inputs, 1 output: softmax-family Bp ops.
        cases.add(new OpCase("SoftmaxBp", () -> build3In1Out((sd, x, y, z) -> new SoftmaxBp(sd, x, y, z, -1).outputVariable())));
        cases.add(new OpCase("LogSoftMaxDerivative", () -> build3In1Out((sd, x, y, z) -> new LogSoftMaxDerivative(sd, x, y, z).outputVariable())));

        // Unique shape: center broadcasts against a 2D [batch, features] input/gradOutput.
        cases.add(new OpCase("CenterAndSharpenBp", SecondOrderGradientTestActivations::buildCenterAndSharpenBp));

        return cases;
    }

    private interface Op2In1Out {
        SDVariable apply(SameDiff sd, SDVariable x, SDVariable g);
    }

    private interface Op3In1Out {
        SDVariable apply(SameDiff sd, SDVariable x, SDVariable y, SDVariable z);
    }

    private interface Op3In2Out {
        List<SDVariable> apply(SameDiff sd, SDVariable x, SDVariable y, SDVariable z);
    }

    private static SameDiff build1In1Out(BiFunction<SameDiff, SDVariable, SDVariable> opFn) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X));
        SDVariable out = opFn.apply(sd, x);
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff build2In1Out(Op2In1Out opFn) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X));
        SDVariable g = sd.var("g", Nd4j.create(G));
        SDVariable out = opFn.apply(sd, x, g);
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff build3In1Out(Op3In1Out opFn) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X));
        SDVariable y = sd.var("y", Nd4j.create(Y));
        SDVariable z = sd.var("z", Nd4j.create(G));
        SDVariable out = opFn.apply(sd, x, y, z);
        SDVariable w = sd.var("w", Nd4j.create(W));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff build3In2Out(Op3In2Out opFn) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.create(X));
        SDVariable y = sd.var("y", Nd4j.create(Y));
        SDVariable z = sd.var("z", Nd4j.create(G));
        List<SDVariable> outs = opFn.apply(sd, x, y, z);
        SDVariable w1 = sd.var("w1", Nd4j.create(W));
        SDVariable w2 = sd.var("w2", Nd4j.create(ALPHA_TENSOR));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCenterAndSharpenBp() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", Nd4j.create(new double[][]{{0.4, -0.6, 0.8}, {-0.3, 0.5, -0.7}}));
        SDVariable center = sd.var("center", Nd4j.create(new double[]{0.2, -0.1, 0.3}));
        SDVariable gradOutput = sd.var("gradOutput", Nd4j.create(new double[][]{{0.5, 0.7, -0.4}, {0.6, -0.2, 0.3}}));
        List<SDVariable> outs = new CenterAndSharpenBp(sd, input, center, gradOutput, 0.07).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[][]{{0.3, 0.9, -0.5}, {0.2, -0.4, 0.6}}));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.4, -0.6, 0.8}));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }
}
