/*
 *  ******************************************************************************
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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELUBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.nd4j.linalg.indexing.NDArrayIndex.all;
import static org.nd4j.linalg.indexing.NDArrayIndex.interval;

/**
 * Layout and dtype contract for fused_gelu and fused_gelu_bp: x * sigmoid(1.702 x).
 *
 * Both helpers address every operand through its own shape and strides. C, F, offset,
 * stepped and transposed operands, mixed layouts, caller-provided outputs and in-place
 * execution must all match a double-precision reference computed from the stored
 * (already rounded) inputs. Elements of an output's base array that lie outside the
 * written view must be left untouched. Double computes in double; every narrower float
 * type computes in float and rounds once at the store.
 */
public class FusedGeluLayoutTest {

    private static final long ROWS = 300;
    // ROWS * COLS exceeds one pass of the fused_gelu launch grid, so the CUDA
    // grid-stride loop runs more than once.
    private static final long COLS = 257;
    private static final double SCALE = 1.702;
    private static final double SENTINEL = 3.0;

    private static final DataType[] DTYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

    enum Layout { C, F, OFFSET, STEPPED, TRANSPOSED }

    enum Alias { NONE, INPUT, GRAD_OUT }

    /** A [ROWS, COLS] operand and the array that owns its storage. */
    private static final class Operand {
        final INDArray view;
        final INDArray base;
        // Indices of the view inside base; null when the view covers all of base.
        final INDArrayIndex[] region;

        Operand(INDArray view, INDArray base, INDArrayIndex[] region) {
            this.view = view;
            this.base = base;
            this.region = region;
        }
    }

    static Stream<Arguments> forwardCases() {
        Object[][] layouts = {
                {Layout.C, Layout.C, false},
                {Layout.F, Layout.F, false},
                {Layout.F, Layout.C, false},
                {Layout.C, Layout.F, false},
                {Layout.OFFSET, Layout.OFFSET, false},
                {Layout.STEPPED, Layout.C, false},
                {Layout.C, Layout.STEPPED, false},
                {Layout.TRANSPOSED, Layout.STEPPED, false},
                {Layout.C, Layout.C, true},
                {Layout.F, Layout.F, true},
                {Layout.STEPPED, Layout.STEPPED, true},
        };
        List<Arguments> cases = new ArrayList<>();
        for (DataType dt : DTYPES)
            for (Object[] l : layouts)
                cases.add(Arguments.of(dt, l[0], l[1], l[2]));
        return cases.stream();
    }

    static Stream<Arguments> backwardCases() {
        Object[][] layouts = {
                {Layout.C, Layout.C, Layout.C, Alias.NONE},
                {Layout.F, Layout.F, Layout.F, Alias.NONE},
                {Layout.F, Layout.C, Layout.STEPPED, Alias.NONE},
                {Layout.STEPPED, Layout.TRANSPOSED, Layout.OFFSET, Alias.NONE},
                {Layout.OFFSET, Layout.STEPPED, Layout.C, Alias.NONE},
                {Layout.C, Layout.STEPPED, Layout.STEPPED, Alias.GRAD_OUT},
                {Layout.STEPPED, Layout.F, Layout.STEPPED, Alias.INPUT},
        };
        List<Arguments> cases = new ArrayList<>();
        for (DataType dt : DTYPES)
            for (Object[] l : layouts)
                cases.add(Arguments.of(dt, l[0], l[1], l[2], l[3]));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1}->{2} inPlace={3}")
    @MethodSource("forwardCases")
    void forwardMatchesReference(DataType dt, Layout inLayout, Layout outLayout, boolean inPlace) {
        Nd4j.getRandom().setSeed(42);
        Operand x = operand(dt, inLayout, randomValues(dt));
        Operand z = inPlace ? x : operand(dt, outLayout, sentinelValues(dt));

        double[] xs = doubles(x.view);
        INDArray before = z.region != null ? z.base.dup() : null;

        Nd4j.exec(new FusedGELU(x.view, z.view));

        double[] actual = doubles(z.view);
        double tol = tolerance(dt);
        for (int i = 0; i < xs.length; i++) {
            double sig = 1.0 / (1.0 + Math.exp(-SCALE * xs[i]));
            double expected = xs[i] * sig;
            assertEquals(expected, actual[i], tol * Math.max(1.0, Math.abs(expected)),
                    "fused_gelu " + dt + " " + inLayout + "->" + outLayout + " differs at element " + i
                            + " for x=" + xs[i]);
        }
        assertOutsideRegionUntouched(z, before);
    }

    @ParameterizedTest(name = "{0} x={1} gradOut={2} gradIn={3} alias={4}")
    @MethodSource("backwardCases")
    void backwardMatchesReference(DataType dt, Layout xLayout, Layout gLayout, Layout outLayout, Alias alias) {
        Nd4j.getRandom().setSeed(7);
        Operand x = operand(dt, xLayout, randomValues(dt));
        Operand g = operand(dt, gLayout, randomValues(dt));
        Operand di;
        switch (alias) {
            case INPUT:
                di = x;
                break;
            case GRAD_OUT:
                di = g;
                break;
            default:
                di = operand(dt, outLayout, sentinelValues(dt));
        }

        double[] xs = doubles(x.view);
        double[] gs = doubles(g.view);
        INDArray before = di.region != null ? di.base.dup() : null;

        Nd4j.exec(new FusedGELUBp(x.view, g.view, di.view));

        double[] actual = doubles(di.view);
        double tol = tolerance(dt);
        for (int i = 0; i < xs.length; i++) {
            double sig = 1.0 / (1.0 + Math.exp(-SCALE * xs[i]));
            double expected = gs[i] * (sig + xs[i] * SCALE * sig * (1.0 - sig));
            assertEquals(expected, actual[i], tol * Math.max(1.0, Math.abs(expected)),
                    "fused_gelu_bp " + dt + " x=" + xLayout + " gradOut=" + gLayout + " gradIn=" + outLayout
                            + " alias=" + alias + " differs at element " + i + " for x=" + xs[i]
                            + ", gradOut=" + gs[i]);
        }
        assertOutsideRegionUntouched(di, before);
    }

    @Test
    void writesOutputOfAnotherFloatType() {
        // computed in the input's type, rounded once into the output's
        INDArray x = Nd4j.rand(DataType.DOUBLE, 4, 5);
        INDArray z = Nd4j.create(DataType.FLOAT, 4, 5);
        Nd4j.exec(new FusedGELU(x, z));
        assertEquals(Nd4j.exec(new FusedGELU(x))[0].castTo(DataType.FLOAT), z);
    }

    @Test
    void rejectsIntegerOutput() {
        INDArray x = Nd4j.rand(DataType.FLOAT, 4, 5);
        INDArray z = Nd4j.create(DataType.INT32, 4, 5);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new FusedGELU(x, z)));
    }

    @Test
    void rejectsOutputShapeMismatch() {
        INDArray x = Nd4j.rand(DataType.FLOAT, 4, 5);
        INDArray z = Nd4j.create(DataType.FLOAT, 5, 4);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new FusedGELU(x, z)));
    }

    @Test
    void widensMixedFloatGradientAndRejectsIntegerGradIn() {
        INDArray x = Nd4j.rand(DataType.DOUBLE, 4, 5);
        INDArray g = Nd4j.rand(DataType.FLOAT, 4, 5);
        INDArray di = Nd4j.create(DataType.DOUBLE, 4, 5);
        Nd4j.exec(new FusedGELUBp(x, g, di));
        INDArray expected = Nd4j.create(DataType.DOUBLE, 4, 5);
        Nd4j.exec(new FusedGELUBp(x, g.castTo(DataType.DOUBLE), expected));
        assertEquals(expected, di);

        INDArray intGradIn = Nd4j.create(DataType.INT32, 4, 5);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new FusedGELUBp(x, g, intGradIn)));
    }

    @Test
    void rejectsGradientShapeMismatch() {
        INDArray x = Nd4j.rand(DataType.FLOAT, 4, 5);
        INDArray g = Nd4j.rand(DataType.FLOAT, 4, 5);
        INDArray di = Nd4j.create(DataType.FLOAT, 2, 10);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new FusedGELUBp(x, g, di)));
    }

    private static Operand operand(DataType dt, Layout layout, INDArray values) {
        INDArray base;
        INDArray view;
        INDArrayIndex[] region = null;
        switch (layout) {
            case C:
                base = Nd4j.create(dt, new long[]{ROWS, COLS}, 'c');
                view = base;
                break;
            case F:
                base = Nd4j.create(dt, new long[]{ROWS, COLS}, 'f');
                view = base;
                break;
            case OFFSET:
                base = Nd4j.create(dt, new long[]{ROWS + 3, COLS}, 'c').assign(SENTINEL);
                region = new INDArrayIndex[]{interval(3, ROWS + 3), all()};
                view = base.get(region);
                break;
            case STEPPED:
                base = Nd4j.create(dt, new long[]{2 * ROWS, 2 * COLS + 1}, 'c').assign(SENTINEL);
                region = new INDArrayIndex[]{interval(0, 2, 2 * ROWS, false), interval(1, 2, 2 * COLS + 1, false)};
                view = base.get(region);
                break;
            case TRANSPOSED:
                base = Nd4j.create(dt, new long[]{COLS, ROWS}, 'c');
                view = base.transpose();
                break;
            default:
                throw new IllegalArgumentException("Unknown layout " + layout);
        }
        assertArrayEquals(new long[]{ROWS, COLS}, view.shape(), layout + " operand has the wrong shape");
        if (region != null)
            assertTrue(view.isView(), layout + " operand must be a view of its base");
        view.assign(values);
        return new Operand(view, base, region);
    }

    private static INDArray randomValues(DataType dt) {
        return Nd4j.rand(DataType.DOUBLE, ROWS, COLS).muli(8.0).subi(4.0).castTo(dt);
    }

    private static INDArray sentinelValues(DataType dt) {
        return Nd4j.create(dt, ROWS, COLS).assign(SENTINEL);
    }

    private static void assertOutsideRegionUntouched(Operand out, INDArray before) {
        if (out.region == null)
            return;
        INDArray after = out.base.dup();
        after.get(out.region).assign(before.get(out.region));
        assertArrayEquals(doubles(before), doubles(after), 0.0,
                "elements of the output base array outside the written view changed");
    }

    private static double[] doubles(INDArray array) {
        return array.dup('c').castTo(DataType.DOUBLE).data().asDouble();
    }

    private static double tolerance(DataType dt) {
        switch (dt) {
            case DOUBLE:
                return 1e-12;
            case FLOAT:
                return 4e-6;
            case HALF:
                return 1e-3;
            case BFLOAT16:
                return 8e-3;
            default:
                throw new IllegalArgumentException("Unsupported dtype " + dt);
        }
    }
}
