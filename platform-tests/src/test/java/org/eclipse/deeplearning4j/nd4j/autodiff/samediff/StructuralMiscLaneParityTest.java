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

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.shape.MergeMax;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MergeAddOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.util.Map;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Targeted regression coverage for the cross / mergemax KernelSpec rows: a bare, bodyless
 * cross row or an UNSUPPORTED-category mergemax row aborts CPU KernelSpec builtin registration
 * for every DSP test, so this guards against that regression, plus covers the mergemax/mergeadd
 * variadic bodies (ADR-0141 Sec.1):
 *
 * <ul>
 *   <li>cross is not a bare, bodyless {@code KernelCategory::MATMUL} row. It has a real body
 *       expressed via four {@code
 *       ExprGraph::inputShifted(i, offset)} calls (category {@code BINARY_ELEMENTWISE},
 *       {@code usesOffsetRead(true)}), reproducing {@code c_k = a_(k+1)*b_(k+2) - a_(k+2)*b_(k+1)
 *       mod 3} along the last axis exactly as {@code helpers::cross}/{@code crossBatched} do.
 *       {@code usesOffsetRead(true)} keeps the row out of same-position chain fusion
 *       (FusionPass.cpp/KernelSpecFusedMembers.cpp) independently of admission.
 *       <p>CPU-MLIR, Triton, and Vulkan carry real {@code ExprOp::INPUT_SHIFTED} codegen:
 *       each lane's {@code ExprLaneTable} maps the op to a lookup into a per-lane
 *       {@code shiftedInputs} map pre-populated by {@code kernelspec::collectInputShiftedUses}
 *       (KernelExpr.cpp, run once ahead of {@code emitKernelExprMap}), and the address itself is
 *       folded by the one shared template {@code kernelspec::kspecFoldShiftedPosition}
 *       (KernelExprMlirEmitter.h), which in turn delegates its wrap-around arithmetic to
 *       {@code kernelspec::shiftedAxisCoordinate} (LayoutIndexTemplates.h) -- CPU and Vulkan via
 *       {@code kspecReadShiftedPosition}'s scalar-index instantiation, Triton via its own
 *       tensor-splat instantiation in {@code TritonKernelExprLane.cpp}'s {@code
 *       foldShiftedPosition}. No lane re-derives the zero-last-scale/mod-extent/scale/add
 *       formula itself. Whether cross compiles in a lane -- Vulkan, NVRTC and PTX included -- is
 *       the central registry's coverage verdict for its row, read from that lane's registered
 *       translation (or explicit rejection) of {@code ExprOp::INPUT_SHIFTED}.
 *   <li>cross.cpp's {@code addTraits()} states {@code OP_TRAIT_BINARY_ELEMENTWISE |
 *       OP_TRAIT_FULLY_WRITING | OP_TRAIT_OFFSET_READ}, matching the row's category truthfully.
 *   <li>mergemax's and mergeadd's bodies are not fixed at N=2. {@code
 *       KernelSpecBuilder::variadicFold(2, ...)} lets {@code admitKernelExpr} resolve a fresh
 *       concrete {@code KernelSpec} at the call's actual wired arity (KernelExprEmitter.cpp's
 *       {@code resolveVariadicKernelSpec}), so a 3+-input call is admitted and folds pairwise
 *       through the same NaN-aware combine (mergemax) / plain IEEE {@code +} seeded at {@code
 *       g.c(0.0)} (mergeadd) as N=2, instead of declining by a fixed-arity check.
 *   <li>mergemax.cpp/mergeadd.cpp's {@code addTraits()} state {@code
 *       OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_VARIADIC_ELEMENTWISE | OP_TRAIT_FULLY_WRITING}
 *       (the {@code VARIADIC_ELEMENTWISE} bit records that the body folds a variadic, not fixed,
 *       list of same-position inputs).
 *   <li>{@code vulkanReduceRowCovered} (VulkanOpLowerings.cpp) requires
 *       {@code reduction.present || reduceArgs.expansion != NONE || !reduceOutputRows.empty()}
 *       before auto-claiming a REDUCTION-category row, preventing a category-only admission hole
 *       that a row like mergemax could otherwise fall through.
 * </ul>
 *
 * <p>This file is deliberately narrow. {@code MiscMathLaneParityTest} already delivers
 * catalog-identity + functional coverage for all 19+ misc-math ops including cross, mergemax,
 * and mergeadd; this file does not duplicate that. It instead adds catalog-shape checks plus
 * dtype/view coverage not already present there.
 *
 * <p><b>CATEGORY_TRAIT_MISSING closed:</b> {@code KernelSpecConsistency.cpp}'s {@code
 * CATEGORY_TRAIT_MISSING} check requires a CANONICAL row's op-local descriptor traits ({@code
 * descriptor->getTraits64()}, i.e. what the op's own {@code addTraits()} states -- not the
 * KernelSpec row's {@code .traits(...)} call, which is checked separately for subset-ness by
 * {@code TRAIT_DRIFT}) to contain {@code kernelCategoryTrait(category)}. For {@code
 * BINARY_ELEMENTWISE} that bit is {@code OP_TRAIT_BINARY_ELEMENTWISE}; cross.cpp, merge_max.cpp,
 * and merge_add.cpp's {@code addTraits()} calls above all state it, closing the exact
 * {@code [CATEGORY_TRAIT_MISSING] cross/mergeadd/mergemax: row category ... is not stated by the
 * op-local descriptor's traits} failure. This is
 * confirmed by direct source inspection (a syntax-only checker, not
 * a real build/test run), so {@link #crossRowIsBodyBearingBinaryElementwise} and the mergemax/
 * mergeadd catalog-shape tests below assert only the row shape, not {@code
 * kernelSpecCatalogIssueCount()} itself; a real {@code catalogHasNoIssues()} run remains the
 * authoritative confirmation.
 */
class StructuralMiscLaneParityTest {

    private static String catalogReport() {
        return Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
    }

    // ======================================================================
    // Regression guard: KernelSpec builtin registration must not abort. A bare "cross" BINARY
    // row or an UNSUPPORTED-category "mergemax" row fails
    // KernelSpec::validate(), which THROW_EXCEPTIONs out of kernelspec builtin registration --
    // every single DSP-touching test in the JVM would fail at that point, not just this one. This
    // test's real assertion is simply that the catalog call completes at all.
    // ======================================================================

    @Test
    void kernelSpecCatalogReportGenerationDoesNotAbort() {
        NativeOps nativeOps = Nd4j.getNativeOps();
        String report = nativeOps.kernelSpecCatalogRegistrationReport();
        assertFalse(report == null || report.isEmpty(),
                "kernelSpecCatalogRegistrationReport() returned nothing -- KernelSpec builtin registration "
                        + "may be aborting");
    }

    // ======================================================================
    // cross: body-bearing BINARY_ELEMENTWISE row (ADR-0141
    // Sec.1) -- confirms the row is a real ExprGraph::inputShifted() body under
    // KernelSpec.cpp's "spec name=..." report format (hasBody==true), not a
    // bodyless "opRow name=\"cross\" ... category=MATMUL" row.
    // ======================================================================

    // (Functional cross-product correctness is already covered by
    // MiscMathLaneParityTest#crossComputesRightHandedProduct -- not duplicated here.)

    @Test
    void crossRowIsBodyBearingBinaryElementwise() {
        String report = catalogReport();
        Pattern crossSpec = Pattern.compile(
                "spec name=\"cross\"[\\s\\S]{0,200}category=BINARY_ELEMENTWISE");
        assertTrue(crossSpec.matcher(report).find(),
                "expected a body-bearing spec name=\"cross\" ... category=BINARY_ELEMENTWISE "
                        + "entry in the KernelSpec catalog report (not a bodyless opRow MATMUL "
                        + "row):\n"
                        + report);
    }

    // ======================================================================
    // mergemax / mergeadd: body-bearing BINARY_ELEMENTWISE rows. Both admit
    // a 3+-input call at its actual wired arity via variadicFold(2, ...), instead of declining by
    // a fixed-arity check; the row's reported category/shape below is unaffected by arity.
    // Functional NaN-exactness,
    // 3-input correctness, and the plain max/add
    // correctness checks already live in MiscMathLaneParityTest (mergemaxNaNExactness,
    // mergemaxThreeInputsComputesElementwiseMax, mergeaddThreeInputsComputesElementwiseSum,
    // mergemaxComputesElementwiseMaximum, mergeaddComputesElementwiseSum). This file adds only
    // the catalog-shape check plus dtype/view coverage not already present there.
    // ======================================================================

    @Test
    void mergemaxRowIsBodyBearingBinaryElementwise() {
        String report = catalogReport();
        Pattern mergemaxSpec = Pattern.compile(
                "spec name=\"mergemax\"[\\s\\S]{0,200}category=BINARY_ELEMENTWISE");
        assertTrue(mergemaxSpec.matcher(report).find(),
                "expected a body-bearing spec name=\"mergemax\" ... category=BINARY_ELEMENTWISE "
                        + "entry in the KernelSpec catalog report (not UNSUPPORTED):\n" + report);
    }

    @Test
    void mergeaddRowIsBodyBearingBinaryElementwise() {
        String report = catalogReport();
        Pattern mergeaddSpec = Pattern.compile(
                "spec name=\"mergeadd\"[\\s\\S]{0,200}category=BINARY_ELEMENTWISE");
        assertTrue(mergeaddSpec.matcher(report).find(),
                "expected a body-bearing spec name=\"mergeadd\" ... category=BINARY_ELEMENTWISE "
                        + "entry in the KernelSpec catalog report:\n" + report);
    }

    @Test
    void mergemaxIntegerDtypeMatchesNative() {
        // KDT_INTEGER_TYPES is part of the admitted dtype mask (KDT_FLOAT_TYPES |
        // KDT_INTEGER_TYPES, deliberately excluding KDT_BOOL -- helpers/cpu/merge.cpp's
        // mergeMax_ is only BUILD_SINGLE_TEMPLATE-instantiated over SD_NUMERIC_TYPES, which has
        // no BOOL, even though DECLARE_TYPES(mergemax) accepts ANY at the type-check level).
        INDArray a = Nd4j.createFromArray(new int[]{1, 5, 3});
        INDArray b = Nd4j.createFromArray(new int[]{4, 2, 6});
        INDArray out = Nd4j.exec(new MergeMax(a, b))[0];
        assertArrayEquals(new int[]{4, 5, 6}, out.dup('c').data().asInt());
    }

    @Test
    void mergemaxStridedViewMatchesNative() {
        // getColumn(0) returns a genuine strided (non-contiguous) view, not a copy -- exercises
        // the views/strides coverage this catalog-shape check requires.
        INDArray full = Nd4j.createFromArray(new float[]{1f, 9f, 5f, 9f, 3f, 9f}).reshape(3, 2);
        INDArray a = full.getColumn(0); // [1, 5, 3], stride 2
        INDArray b = Nd4j.createFromArray(new float[]{4f, 2f, 6f});
        INDArray out = Nd4j.exec(new MergeMax(a, b))[0];
        assertArrayEquals(new float[]{4f, 5f, 6f}, out.dup('c').data().asFloat());
    }

    @Test
    void mergeaddIntegerDtypeMatchesNative() {
        INDArray a = Nd4j.createFromArray(new int[]{1, 5, 3});
        INDArray b = Nd4j.createFromArray(new int[]{4, 2, 6});
        INDArray out = Nd4j.exec(new MergeAddOp(a, b))[0];
        assertArrayEquals(new int[]{5, 7, 9}, out.dup('c').data().asInt());
    }

    // ======================================================================
    // variadicFold through an actual SameDiff graph (not Nd4j.exec()'s bare-DynamicCustomOp
    // eager path): neither this file's nor MiscMathLaneParityTest's existing 3-input mergemax/
    // mergeadd tests go through a SameDiff graph build + sd.output() call, so none of them can
    // catch a regression specific to the graph/DSP-compiled path (e.g. a 3-input call wired
    // through a plan that still only reads 2 of the 3 inputs). These two close that gap.
    // ======================================================================

    @Test
    void mergemaxThreeInputsThroughSameDiffGraphComputesElementwiseMax() {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable a = sd.constant("a", Nd4j.createFromArray(new float[]{1f, 5f, 9f}));
            SDVariable b = sd.constant("b", Nd4j.createFromArray(new float[]{4f, 2f, 3f}));
            SDVariable c = sd.constant("c", Nd4j.createFromArray(new float[]{0f, 8f, 7f}));
            SDVariable out = new MergeMax(sd, a, b, c).outputVariable();
            Map<String, INDArray> result = sd.output(Map.of(), out.name());
            assertArrayEquals(new float[]{4f, 8f, 9f},
                    result.get(out.name()).dup('c').data().asFloat());
        }
    }

    @Test
    void mergeaddThreeInputsThroughSameDiffGraphComputesElementwiseSum() {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable a = sd.constant("a", Nd4j.createFromArray(new float[]{1f, 5f, 9f}));
            SDVariable b = sd.constant("b", Nd4j.createFromArray(new float[]{4f, 2f, 3f}));
            SDVariable c = sd.constant("c", Nd4j.createFromArray(new float[]{0f, 8f, 7f}));
            SDVariable out = new MergeAddOp(sd, new SDVariable[]{a, b, c}).outputVariable();
            Map<String, INDArray> result = sd.output(Map.of(), out.name());
            assertArrayEquals(new float[]{5f, 15f, 19f},
                    result.get(out.name()).dup('c').data().asFloat());
        }
    }
}
