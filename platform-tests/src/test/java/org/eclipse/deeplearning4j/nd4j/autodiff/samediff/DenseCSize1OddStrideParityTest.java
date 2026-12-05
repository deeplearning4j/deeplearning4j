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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.HashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Item 9 regression: every dense-C-ordered predicate in the tree (native
 * {@code shape.h}'s {@code isDenseRowMajor}/{@code strideDescendingCAscendingF},
 * {@code kernelspec::VendorTensorLayout::isDenseC}, and until this fix
 * {@code DelegationBackend.cpp}'s own hand-rolled {@code denseCOrdered}) must skip a
 * size-1 axis's stride entirely rather than requiring it equal some canonical value --
 * {@code DelegationBackend.cpp}'s {@code denseCOrdered} is now unified onto
 * {@code VendorTensorLayout::of(array).isDenseC()} (both already had this rule; the
 * duplication itself, not a behavior difference, was the defect).
 *
 * <p>{@link #sizeOneAxisWithInheritedStrideStaysDenseThroughOneDnnMatmul()} builds a
 * {@code [1,3,4]} view by slicing one index out of a C-contiguous {@code [5,3,4]}
 * array's slowest-varying (axis 0) dimension: the view's axis-0 stride is the parent's
 * own stride (12), not whatever a freshly allocated dense {@code [1,3,4]} array would
 * pick -- an "odd" stride on a size-1 axis every one of the predicates above must
 * ignore. The view is nonetheless a genuinely contiguous 12-element memory block
 * (selecting one index of a C-ordered array's outermost axis always is), so a correct
 * classification is "dense" and a oneDNN-backed DSP matmul must read it as-is and match
 * a densified {@code dup()} of the same data bit-for-bit. A predicate that instead
 * required the size-1 axis's own stride to equal a canonical value would misclassify
 * this view as non-dense -- a performance-only regression here, not a correctness one,
 * because every adapter re-densifies on a negative classification -- so this test's
 * real job is pinning the classification itself consistent and documented, which is
 * what {@code DelegationBackend.cpp}'s unification onto one definition guarantees.
 */
class DenseCSize1OddStrideParityTest {

    private static boolean nativeOneDnnAvailable() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        return (backendName.contains("cpu") || backendName.contains("native"))
                && Nd4j.getBackend().buildInfo().contains("HAVE_ONEDNN");
    }

    @Test
    void sizeOneAxisWithInheritedStrideStaysDenseThroughOneDnnMatmul() {
        assumeTrue(nativeOneDnnAvailable(), "oneDNN not available on this backend/build");

        // [5,3,4] C-contiguous (strides [12,4,1]); interval(2,3) on axis 0 keeps the
        // size-1 dim (unlike point(2), which would collapse it) and inherits the
        // parent's axis-0 stride of 12 -- a size-1 axis with a stride that does not
        // match what a freshly allocated dense [1,3,4] array would assign on its own,
        // yet the resulting view is still a contiguous 12-element block (base offsets
        // 24..35) because slicing one index out of the outermost axis of a C-ordered
        // array can never introduce a gap.
        INDArray base = Nd4j.linspace(DataType.FLOAT, 0, 60, 1).reshape(5, 3, 4);
        INDArray oddStrideView = base.get(NDArrayIndex.interval(2, 3), NDArrayIndex.all(), NDArrayIndex.all());
        assertEquals(1, oddStrideView.size(0), "view axis 0");
        assertEquals(3, oddStrideView.size(1), "view axis 1");
        assertEquals(4, oddStrideView.size(2), "view axis 2");

        INDArray rhs = Nd4j.linspace(DataType.FLOAT, 0, 20, 1).reshape(4, 5);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable lhs = sd.placeHolder("lhs", DataType.FLOAT, 1, 3, 4);
            SDVariable rhsVar = sd.placeHolder("rhs", DataType.FLOAT, 4, 5);
            SDVariable reshaped = sd.reshape("reshaped", lhs, 3L, 4L);
            reshaped.mmul("out", rhsVar);
            sd.setOutputs("out");
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> placeholders = new HashMap<>();
            INDArray expected;
            try (INDArray densified = oddStrideView.dup().reshape(3, 4)) {
                expected = densified.mmul(rhs);
            }
            try {
                placeholders.put("lhs", oddStrideView);
                placeholders.put("rhs", rhs);
                try (INDArray actual = sd.output(placeholders, "out").get("out").dup()) {
                    assertEquals(expected, actual,
                            "a [1,3,4] view whose size-1 axis inherits a non-canonical stride must mmul "
                                    + "identically through a oneDNN-backed DSP plan to its densified dup() -- "
                                    + "a dense-C predicate disagreement about the size-1 axis's stride would "
                                    + "show up here as a silently wrong or needlessly-copied result");
                }
            } finally {
                expected.close();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
