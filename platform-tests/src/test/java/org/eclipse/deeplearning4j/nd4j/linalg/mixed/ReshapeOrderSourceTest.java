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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0200 Phase 0: a reshape-family row declares where its op body reads its traversal order
 * (KernelSpec::layoutOrderSource) and the argument decode is the op's own (helpers/ReshapeOrder.h), shared by the op
 * bodies and LayoutContract.
 * <ul>
 *   <li>{@link #nativeReshapeFamilyTraversesItsArgumentOrder} pins every argument convention the shared decode
 *   serves against the numpy-order oracle, helpers off: the op-body refactor onto helpers/ReshapeOrder.h must not move
 *   one element.</li>
 *   <li>{@link #flatten2dTraversesCWhateverItsSecondInputOrder}: flatten_2d always merges in C (flatten_2d.cpp
 *   x->reshape('c', ...)). LayoutContract used to read any two-input RESHAPE row without VALUE_DEPENDENT_SHAPE as
 *   reshapeas and took the second input's order as the traversal, so an 'f'-ordered second input made the contract
 *   state an F copy: the derived oneDNN row (copy_order 'c') declined, and a compiled lane honouring copy_order would
 *   copy in F. With the declared C_ORDER source the oneDNN row runs and equals native for both second-input orders.</li>
 * </ul>
 */
@Isolated
public class ReshapeOrderSourceTest {

    private static final double[] C_TRAVERSAL = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    private static final double[] F_TRAVERSAL = {1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12};

    private static INDArray cMatrix() {
        return Nd4j.createFromArray(new double[][] {{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}});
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

    private static double[] run(String what, DynamicCustomOp op) {
        return withHelpers(false, () -> Nd4j.exec(op)[0].dup().toDoubleVector());
    }

    @Test
    public void nativeReshapeFamilyTraversesItsArgumentOrder() {
        INDArray shape12 = Nd4j.createFromArray(12L);
        INDArray markedF = Nd4j.createFromArray(-102L, 12L);
        INDArray markedC = Nd4j.createFromArray(-99L, 12L);

        assertArrayEquals(F_TRAVERSAL, run("reshape {-102, 12}", DynamicCustomOp.builder("reshape")
                .addInputs(cMatrix()).addIntegerArguments(-102, 12).build()), 0.0,
                "reshape, one input, leading -102: F traversal");
        assertArrayEquals(C_TRAVERSAL, run("reshape {-99, 12}", DynamicCustomOp.builder("reshape")
                .addInputs(cMatrix()).addIntegerArguments(-99, 12).build()), 0.0,
                "reshape, one input, leading -99: C traversal");
        assertArrayEquals(C_TRAVERSAL, run("reshape {12}", DynamicCustomOp.builder("reshape")
                .addInputs(cMatrix()).addIntegerArguments(12).build()), 0.0,
                "reshape, one input, no marker: C traversal");
        assertArrayEquals(F_TRAVERSAL, run("reshape (x, [12]) {-102}", DynamicCustomOp.builder("reshape")
                .addInputs(cMatrix(), shape12).addIntegerArguments(-102).build()), 0.0,
                "reshape, shape input, integer argument -102: F traversal");
        assertArrayEquals(F_TRAVERSAL, run("reshape (x, [-102, 12])", DynamicCustomOp.builder("reshape")
                .addInputs(cMatrix(), markedF).build()), 0.0,
                "reshape, shape input led by -102: F traversal");
        assertArrayEquals(C_TRAVERSAL, run("reshape (x, [-99, 12])", DynamicCustomOp.builder("reshape")
                .addInputs(cMatrix(), markedC).build()), 0.0,
                "reshape, shape input led by -99: C traversal");
        assertArrayEquals(C_TRAVERSAL, run("reshape (x, [12])", DynamicCustomOp.builder("reshape")
                .addInputs(cMatrix(), shape12).build()), 0.0,
                "reshape, shape input without a marker: C traversal");
        assertArrayEquals(F_TRAVERSAL, run("reshape_no_copy {12, -102}", DynamicCustomOp.builder("reshape_no_copy")
                .addInputs(cMatrix()).addIntegerArguments(12, -102).build()), 0.0,
                "reshape_no_copy, trailing -102: F traversal");
        assertArrayEquals(C_TRAVERSAL, run("reshape_no_copy {12, -99}", DynamicCustomOp.builder("reshape_no_copy")
                .addInputs(cMatrix()).addIntegerArguments(12, -99).build()), 0.0,
                "reshape_no_copy, trailing -99: C traversal");
        assertArrayEquals(F_TRAVERSAL, run("reshape_no_copy (x, [12]) {-102}",
                DynamicCustomOp.builder("reshape_no_copy").addInputs(cMatrix(), shape12).addIntegerArguments(-102)
                        .build()), 0.0, "reshape_no_copy, shape input, marker -102: F traversal");

        // reshapeas: the template's own order. A [4, 3] 'f' template receives x's F traversal laid out in F.
        INDArray template = Nd4j.create(DataType.DOUBLE, new long[] {4, 3}, 'f');
        INDArray viaTemplate = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("reshapeas")
                .addInputs(cMatrix(), template).build())[0].dup());
        INDArray expected = Nd4j.create(F_TRAVERSAL, new long[] {4, 3}, 'f');
        assertEquals(expected, viaTemplate, "reshapeas onto an 'f' template: F traversal");
    }

    @Test
    public void flatten2dTraversesCWhateverItsSecondInputOrder() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"),
                "the derived oneDNN flatten_2d row needs HAVE_ONEDNN");

        INDArray x = Nd4j.linspace(DataType.FLOAT, 1, 24, 1).reshape('c', 2, 3, 4);
        double[] cMerged = x.reshape('c', 2, 12).dup().toDoubleVector();
        for (char secondOrder : new char[] {'c', 'f'}) {
            INDArray second = Nd4j.create(DataType.LONG, new long[] {2, 2}, secondOrder);
            String what = "flatten_2d axis 1, second input '" + secondOrder + "'";
            DynamicCustomOp nativeOp = DynamicCustomOp.builder("flatten_2d").addInputs(x, second)
                    .addIntegerArguments(1).build();
            double[] nativeOut = withHelpers(false, () -> Nd4j.exec(nativeOp)[0].dup().toDoubleVector());
            assertArrayEquals(cMerged, nativeOut, 0.0, what + ": native merges in C");

            double[][] helperOut = new double[1][];
            boolean ran = withHelpers(true, () -> HelperEngineTiming.helperRanOn("flatten_2d", HelperEngineTiming.ONEDNN,
                    () -> helperOut[0] = Nd4j.exec(DynamicCustomOp.builder("flatten_2d").addInputs(x, second)
                            .addIntegerArguments(1).build())[0].dup().toDoubleVector()));
            assertTrue(ran, what + ": the derived oneDNN row must run; the row's order source is C, never the "
                    + "second input's order");
            assertArrayEquals(cMerged, helperOut[0], 0.0, what + ": oneDNN copy equals native");
        }
    }
}
