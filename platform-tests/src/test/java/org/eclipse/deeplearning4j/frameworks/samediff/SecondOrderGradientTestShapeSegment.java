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
import org.nd4j.linalg.api.ops.impl.shape.bp.ConcatBp;
import org.nd4j.linalg.api.ops.impl.shape.bp.MergeAvgBp;
import org.nd4j.linalg.api.ops.impl.shape.bp.MergeMaxBp;
import org.nd4j.linalg.api.ops.impl.shape.bp.SliceBp;
import org.nd4j.linalg.api.ops.impl.shape.bp.StridedSliceBp;
import org.nd4j.linalg.api.ops.impl.shape.bp.TileBp;
import org.nd4j.linalg.api.ops.impl.sparse.GraphDisjointUnionBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentSoftmaxBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentMaxBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentMeanBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentMinBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentProdBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentSumBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentMaxBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentMeanBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentMinBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentProdBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentSqrtNBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentSumBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Second-order gradient checks for every backward (Bp) op in the shape/segment family
 * (impl/shape/bp, transforms/segment/bp, transforms/custom/segment/SegmentSoftmaxBp,
 * sparse/GraphDisjointUnionBp) whose {@code doDiff} was implemented for grad-of-grad support. For
 * each op, builds {@code loss = sum(bpOp(...) * w)} (or the multi-output equivalent) in double
 * precision and verifies the analytic {@code doDiff} against GradCheckUtil's numerical second
 * derivative. Input values are fixed and distinct (no ties) so Max/Min's argmax selection and
 * Prod's division by an element stay clear of their kinks. Each case is independently runnable via
 * its own {@code @MethodSource} row.
 */
public class SecondOrderGradientTestShapeSegment extends BaseNd4jTestWithBackends {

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

        // impl/shape/bp
        cases.add(new OpCase("ConcatBp", SecondOrderGradientTestShapeSegment::buildConcatBp));
        cases.add(new OpCase("MergeAvgBp", SecondOrderGradientTestShapeSegment::buildMergeAvgBp));
        cases.add(new OpCase("MergeMaxBp", SecondOrderGradientTestShapeSegment::buildMergeMaxBp));
        cases.add(new OpCase("SliceBp", SecondOrderGradientTestShapeSegment::buildSliceBp));
        cases.add(new OpCase("StridedSliceBp", SecondOrderGradientTestShapeSegment::buildStridedSliceBp));
        cases.add(new OpCase("StridedSliceBp_shrinkAxisMask", SecondOrderGradientTestShapeSegment::buildStridedSliceBpShrinkAxisMask));
        cases.add(new OpCase("TileBp", SecondOrderGradientTestShapeSegment::buildTileBp));

        // transforms/segment/bp (sorted)
        cases.add(new OpCase("SegmentSumBp", SecondOrderGradientTestShapeSegment::buildSegmentSumBp));
        cases.add(new OpCase("SegmentSumBp_emptySegment", SecondOrderGradientTestShapeSegment::buildSegmentSumBpEmptySegment));
        cases.add(new OpCase("SegmentMeanBp", SecondOrderGradientTestShapeSegment::buildSegmentMeanBp));
        cases.add(new OpCase("SegmentMinBp", SecondOrderGradientTestShapeSegment::buildSegmentMinBp));
        cases.add(new OpCase("SegmentMaxBp", SecondOrderGradientTestShapeSegment::buildSegmentMaxBp));
        cases.add(new OpCase("SegmentProdBp", SecondOrderGradientTestShapeSegment::buildSegmentProdBp));

        // transforms/segment/bp (unsorted)
        cases.add(new OpCase("UnsortedSegmentSumBp", SecondOrderGradientTestShapeSegment::buildUnsortedSegmentSumBp));
        cases.add(new OpCase("UnsortedSegmentSumBp_emptySegment", SecondOrderGradientTestShapeSegment::buildUnsortedSegmentSumBpEmptySegment));
        cases.add(new OpCase("UnsortedSegmentMeanBp", SecondOrderGradientTestShapeSegment::buildUnsortedSegmentMeanBp));
        cases.add(new OpCase("UnsortedSegmentMinBp", SecondOrderGradientTestShapeSegment::buildUnsortedSegmentMinBp));
        cases.add(new OpCase("UnsortedSegmentMaxBp", SecondOrderGradientTestShapeSegment::buildUnsortedSegmentMaxBp));
        cases.add(new OpCase("UnsortedSegmentProdBp", SecondOrderGradientTestShapeSegment::buildUnsortedSegmentProdBp));
        cases.add(new OpCase("UnsortedSegmentSqrtNBp", SecondOrderGradientTestShapeSegment::buildUnsortedSegmentSqrtNBp));

        // transforms/custom/segment
        cases.add(new OpCase("SegmentSoftmaxBp", SecondOrderGradientTestShapeSegment::buildSegmentSoftmaxBp));

        // sparse
        cases.add(new OpCase("GraphDisjointUnionBp", SecondOrderGradientTestShapeSegment::buildGraphDisjointUnionBp));

        // Coordinator review fixes: (1) ConcatBp's dynamic-axis constructor path, (2) one
        // ARRAY-input variant per op so every doDiff is exercised with a data input that has no
        // static shape (SDVariable.getShape() returns null for VariableType.ARRAY).
        cases.add(new OpCase("ConcatBp_dynamicAxis", SecondOrderGradientTestShapeSegment::buildConcatBpDynamicAxis));
        cases.add(new OpCase("ConcatBp_arrayInput", SecondOrderGradientTestShapeSegment::buildConcatBpArrayInput));
        cases.add(new OpCase("MergeAvgBp_arrayInput", SecondOrderGradientTestShapeSegment::buildMergeAvgBpArrayInput));
        cases.add(new OpCase("MergeMaxBp_arrayInput", SecondOrderGradientTestShapeSegment::buildMergeMaxBpArrayInput));
        cases.add(new OpCase("SliceBp_arrayInput", SecondOrderGradientTestShapeSegment::buildSliceBpArrayInput));
        cases.add(new OpCase("StridedSliceBp_arrayInput", SecondOrderGradientTestShapeSegment::buildStridedSliceBpArrayInput));
        cases.add(new OpCase("TileBp_arrayInput", SecondOrderGradientTestShapeSegment::buildTileBpArrayInput));
        cases.add(new OpCase("SegmentSumBp_arrayInput", SecondOrderGradientTestShapeSegment::buildSegmentSumBpArrayInput));
        cases.add(new OpCase("SegmentMeanBp_arrayInput", SecondOrderGradientTestShapeSegment::buildSegmentMeanBpArrayInput));
        cases.add(new OpCase("SegmentMinBp_arrayInput", SecondOrderGradientTestShapeSegment::buildSegmentMinBpArrayInput));
        cases.add(new OpCase("SegmentMaxBp_arrayInput", SecondOrderGradientTestShapeSegment::buildSegmentMaxBpArrayInput));
        cases.add(new OpCase("SegmentProdBp_arrayInput", SecondOrderGradientTestShapeSegment::buildSegmentProdBpArrayInput));
        cases.add(new OpCase("UnsortedSegmentSumBp_arrayInput", SecondOrderGradientTestShapeSegment::buildUnsortedSegmentSumBpArrayInput));
        cases.add(new OpCase("UnsortedSegmentMeanBp_arrayInput", SecondOrderGradientTestShapeSegment::buildUnsortedSegmentMeanBpArrayInput));
        cases.add(new OpCase("UnsortedSegmentMinBp_arrayInput", SecondOrderGradientTestShapeSegment::buildUnsortedSegmentMinBpArrayInput));
        cases.add(new OpCase("UnsortedSegmentMaxBp_arrayInput", SecondOrderGradientTestShapeSegment::buildUnsortedSegmentMaxBpArrayInput));
        cases.add(new OpCase("UnsortedSegmentProdBp_arrayInput", SecondOrderGradientTestShapeSegment::buildUnsortedSegmentProdBpArrayInput));
        cases.add(new OpCase("UnsortedSegmentSqrtNBp_arrayInput", SecondOrderGradientTestShapeSegment::buildUnsortedSegmentSqrtNBpArrayInput));
        cases.add(new OpCase("SegmentSoftmaxBp_arrayInput", SecondOrderGradientTestShapeSegment::buildSegmentSoftmaxBpArrayInput));
        cases.add(new OpCase("GraphDisjointUnionBp_arrayInput", SecondOrderGradientTestShapeSegment::buildGraphDisjointUnionBpArrayInput));

        return cases;
    }

    private static SameDiff buildConcatBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x1 = sd.var("x1", Nd4j.create(new double[]{0.4, -0.6}));
        SDVariable x2 = sd.var("x2", Nd4j.create(new double[]{0.8, -0.3, 0.5}));
        SDVariable gradOut = sd.var("gradOut", Nd4j.create(new double[]{0.5, 0.7, -0.4, 0.6, 0.3}));
        SDVariable[] outs = new ConcatBp(sd, 0, x1, x2, gradOut).outputVariables();
        SDVariable w0 = sd.var("w0", Nd4j.create(new double[]{0.3, 0.9}));
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[]{-0.5, 0.2, 0.4}));
        SDVariable loss = outs[0].mul(w0).sum().add(outs[1].mul(w1).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMergeAvgBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x1 = sd.var("x1", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3}));
        SDVariable x2 = sd.var("x2", Nd4j.create(new double[]{0.7, 1.3, -0.6, 2.1}));
        SDVariable x3 = sd.var("x3", Nd4j.create(new double[]{-0.2, 0.9, 1.1, -0.8}));
        SDVariable gradOut = sd.var("gradOut", Nd4j.create(new double[]{0.5, 0.7, -0.4, 0.6}));
        SDVariable[] outs = new MergeAvgBp(sd, new SDVariable[]{x1, x2, x3}, gradOut).outputVariables();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2}));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.25, 0.15, 0.35, 0.45}));
        SDVariable w3 = sd.var("w3", Nd4j.create(new double[]{-0.3, 0.6, 0.1, -0.2}));
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMergeMaxBp() {
        SameDiff sd = SameDiff.create();
        // Distinct per-position values across x1/x2/x3 (no ties) so the winning input is unambiguous.
        SDVariable x1 = sd.var("x1", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3}));
        SDVariable x2 = sd.var("x2", Nd4j.create(new double[]{0.1, 1.3, -0.9, 2.1}));
        SDVariable x3 = sd.var("x3", Nd4j.create(new double[]{-0.5, 0.2, 1.5, 0.9}));
        SDVariable gradOut = sd.var("gradOut", Nd4j.create(new double[]{0.5, 0.7, -0.4, 0.6}));
        SDVariable[] outs = new MergeMaxBp(sd, new SDVariable[]{x1, x2, x3}, gradOut).outputVariables();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2}));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.25, 0.15, 0.35, 0.45}));
        SDVariable w3 = sd.var("w3", Nd4j.create(new double[]{-0.3, 0.6, 0.1, -0.2}));
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSliceBp() {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.var("in", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3}));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7}));
        SDVariable out = new SliceBp(sd, in, gradient, new int[]{1}, new int[]{2}).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildStridedSliceBp() {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.var("in", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3}));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, -0.3}));
        SDVariable out = new StridedSliceBp(sd, in, gradient, new long[]{1}, new long[]{4}, new long[]{2},
                0, 0, 0, 0, 0).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildStridedSliceBpShrinkAxisMask() {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.var("in", Nd4j.create(new double[][]{
                {0.1, 0.2, 0.3, 0.4},
                {0.5, 0.6, 0.7, 0.8},
                {0.9, 1.0, 1.1, 1.2}
        }));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4, 0.6}));
        // shrinkAxisMask bit 0 set: axis 0 is shrunk away, gradient has the shrunk (rank-1) shape.
        SDVariable out = new StridedSliceBp(sd, in, gradient, new long[]{1, 0}, new long[]{2, 4}, new long[]{1, 1},
                0, 0, 0, 0, 1).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(new double[][]{
                {0.3, 0.9, -0.5, 0.2},
                {-0.3, 0.6, 0.1, -0.2},
                {0.4, -0.2, 0.3, 0.5}
        }));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildTileBp() {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.var("in", Nd4j.create(new double[]{0.4, -0.6, 0.3}));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4, 0.6, 0.3, -0.2}));
        SDVariable out = new TileBp(sd, in, gradient, new long[]{2}).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSegmentSumBp() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.var("data", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3, 0.5}));
        SDVariable segmentIds = sd.var("segmentIds", Nd4j.createFromArray(0, 0, 1, 1, 2));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new SegmentSumBp(sd, data, segmentIds, gradient).outputVariables()[0];
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSegmentSumBpEmptySegment() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.var("data", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3}));
        // Sorted but non-consecutive ids: segment 1 is empty (no row maps to it).
        SDVariable segmentIds = sd.var("segmentIds", Nd4j.createFromArray(0, 0, 2, 2));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new SegmentSumBp(sd, data, segmentIds, gradient).outputVariables()[0];
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSegmentMeanBp() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.var("data", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3, 0.5}));
        SDVariable segmentIds = sd.var("segmentIds", Nd4j.createFromArray(0, 0, 1, 1, 2));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new SegmentMeanBp(sd, data, segmentIds, gradient).outputVariables()[0];
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSegmentMinBp() {
        SameDiff sd = SameDiff.create();
        // Distinct values within each segment (no ties) for an unambiguous argmin.
        SDVariable data = sd.var("data", Nd4j.create(new double[]{0.6, -0.4, 0.9, -0.3, 0.2}));
        SDVariable segmentIds = sd.var("segmentIds", Nd4j.createFromArray(0, 0, 1, 1, 2));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new SegmentMinBp(sd, data, segmentIds, gradient).outputVariables()[0];
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSegmentMaxBp() {
        SameDiff sd = SameDiff.create();
        // Same distinct-valued data as SegmentMinBp; max picks the other element in each segment.
        SDVariable data = sd.var("data", Nd4j.create(new double[]{0.6, -0.4, 0.9, -0.3, 0.2}));
        SDVariable segmentIds = sd.var("segmentIds", Nd4j.createFromArray(0, 0, 1, 1, 2));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new SegmentMaxBp(sd, data, segmentIds, gradient).outputVariables()[0];
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSegmentProdBp() {
        SameDiff sd = SameDiff.create();
        // All-nonzero data (no zero-count kink) so the plain prod/x branch applies throughout.
        SDVariable data = sd.var("data", Nd4j.create(new double[]{0.6, -0.4, 0.9, -0.3, 1.2}));
        SDVariable segmentIds = sd.var("segmentIds", Nd4j.createFromArray(0, 0, 1, 1, 2));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new SegmentProdBp(sd, data, segmentIds, gradient).outputVariables()[0];
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUnsortedSegmentSumBp() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.var("data", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3, 0.5}));
        SDVariable segmentIds = sd.var("segmentIds", Nd4j.createFromArray(2, 0, 1, 0, 2));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new UnsortedSegmentSumBp(sd, data, segmentIds, gradient, 3).outputVariables()[0];
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUnsortedSegmentSumBpEmptySegment() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.var("data", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3}));
        // Unsorted ids covering only {0,2} out of [0,3): segment 1 is empty.
        SDVariable segmentIds = sd.var("segmentIds", Nd4j.createFromArray(2, 0, 2, 0));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new UnsortedSegmentSumBp(sd, data, segmentIds, gradient, 3).outputVariables()[0];
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUnsortedSegmentMeanBp() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.var("data", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3, 0.5}));
        SDVariable segmentIds = sd.var("segmentIds", Nd4j.createFromArray(2, 0, 1, 0, 2));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new UnsortedSegmentMeanBp(sd, data, segmentIds, gradient, 3).outputVariables()[0];
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUnsortedSegmentMinBp() {
        SameDiff sd = SameDiff.create();
        // Distinct values within each segment (no ties): seg0={idx1,idx3}, seg1={idx2}, seg2={idx0,idx4}.
        SDVariable data = sd.var("data", Nd4j.create(new double[]{0.6, -0.4, 0.9, -0.3, 0.2}));
        SDVariable segmentIds = sd.var("segmentIds", Nd4j.createFromArray(2, 0, 1, 0, 2));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new UnsortedSegmentMinBp(sd, data, segmentIds, gradient, 3).outputVariables()[0];
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUnsortedSegmentMaxBp() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.var("data", Nd4j.create(new double[]{0.6, -0.4, 0.9, -0.3, 0.2}));
        SDVariable segmentIds = sd.var("segmentIds", Nd4j.createFromArray(2, 0, 1, 0, 2));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new UnsortedSegmentMaxBp(sd, data, segmentIds, gradient, 3).outputVariables()[0];
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUnsortedSegmentProdBp() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.var("data", Nd4j.create(new double[]{0.6, -0.4, 0.9, -0.3, 1.2}));
        SDVariable segmentIds = sd.var("segmentIds", Nd4j.createFromArray(2, 0, 1, 0, 2));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new UnsortedSegmentProdBp(sd, data, segmentIds, gradient, 3).outputVariables()[0];
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUnsortedSegmentSqrtNBp() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.var("data", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3, 0.5}));
        SDVariable segmentIds = sd.var("segmentIds", Nd4j.createFromArray(2, 0, 1, 0, 2));
        SDVariable gradient = sd.var("gradient", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new UnsortedSegmentSqrtNBp(sd, data, segmentIds, gradient, 3).outputVariables()[0];
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSegmentSoftmaxBp() {
        SameDiff sd = SameDiff.create();
        SDVariable logits = sd.var("logits", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3, 0.5}));
        SDVariable segmentIds = sd.var("segmentIds", Nd4j.createFromArray(0, 0, 1, 1, 2));
        SDVariable fwdOut = sd.var("fwdOut", Nd4j.create(new double[]{0.6, 0.4, 0.3, 0.7, 1.0}));
        SDVariable gradOut = sd.var("gradOut", Nd4j.create(new double[]{0.5, 0.7, -0.4, 0.6, 0.3}));
        SDVariable out = new SegmentSoftmaxBp(sd, logits, segmentIds, fwdOut, gradOut, 3).outputVariable();
        SDVariable w = sd.var("w", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildGraphDisjointUnionBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x0 = sd.var("x0", Nd4j.create(new double[][]{{0.1, 0.2, 0.3}, {0.4, 0.5, 0.6}}));
        SDVariable x1 = sd.var("x1", Nd4j.create(new double[][]{{0.7, 0.8, 0.9}, {1.0, 1.1, 1.2}, {1.3, 1.4, 1.5}}));
        SDVariable vals0 = sd.var("vals0", Nd4j.create(new double[]{0.1, 0.2, 0.3, 0.4}));
        SDVariable vals1 = sd.var("vals1", Nd4j.create(new double[]{0.5, 0.6, 0.7, 0.8, 0.9}));
        SDVariable colIdx0 = sd.var("colIdx0", Nd4j.createFromArray(0, 1, 0, 1));
        SDVariable colIdx1 = sd.var("colIdx1", Nd4j.createFromArray(0, 1, 2, 0, 1));
        SDVariable rowPtr0 = sd.var("rowPtr0", Nd4j.createFromArray(0, 2, 4));
        SDVariable rowPtr1 = sd.var("rowPtr1", Nd4j.createFromArray(0, 2, 3, 5));
        SDVariable dXCombined = sd.var("dXCombined", Nd4j.create(new double[][]{
                {0.1, -0.2, 0.3}, {-0.4, 0.5, -0.6}, {0.7, -0.8, 0.9}, {-1.0, 1.1, -1.2}, {1.3, -1.4, 1.5}
        }));
        SDVariable dValsCombined = sd.var("dValsCombined", Nd4j.create(new double[]{
                0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8, -0.9, 1.0
        }));

        SDVariable[] outs = new GraphDisjointUnionBp(sd,
                new SDVariable[]{x0, x1}, new SDVariable[]{vals0, vals1},
                new SDVariable[]{colIdx0, colIdx1}, new SDVariable[]{rowPtr0, rowPtr1},
                dXCombined, dValsCombined).outputVariables();

        SDVariable wx0 = sd.var("wx0", Nd4j.create(new double[][]{{0.3, 0.9, -0.5}, {0.2, -0.4, 0.6}}));
        SDVariable wx1 = sd.var("wx1", Nd4j.create(new double[][]{{-0.3, 0.6, 0.1}, {-0.2, 0.4, -0.5}, {0.3, -0.2, 0.5}}));
        SDVariable wv0 = sd.var("wv0", Nd4j.create(new double[]{0.4, -0.3, 0.5, -0.6}));
        SDVariable wv1 = sd.var("wv1", Nd4j.create(new double[]{0.3, -0.4, 0.6, -0.5, 0.2}));

        SDVariable loss = outs[0].mul(wx0).sum()
                .add(outs[1].mul(wx1).sum())
                .add(outs[2].mul(wv0).sum())
                .add(outs[3].mul(wv1).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildConcatBpDynamicAxis() {
        SameDiff sd = SameDiff.create();
        SDVariable x1 = sd.var("x1dyn", Nd4j.create(new double[][]{{0.4, -0.6}, {0.2, 0.1}}));
        SDVariable x2 = sd.var("x2dyn", Nd4j.create(new double[][]{{0.8, -0.3, 0.5}, {-0.7, 0.9, 0.3}}));
        SDVariable gradOut = sd.var("gradOutDyn", Nd4j.create(new double[][]{
                {0.5, 0.7, -0.4, 0.6, 0.3},
                {-0.2, 0.4, 0.1, -0.5, 0.2}
        }));
        // Dynamic-axis constructor: axis (1, not the field default of 0) is the trailing input.
        SDVariable axis = sd.var("axisDyn", Nd4j.createFromArray(1));
        SDVariable[] outs = new ConcatBp(sd, x1, x2, gradOut, axis).outputVariables();
        SDVariable w0 = sd.var("w0dyn", Nd4j.create(new double[][]{{0.3, 0.9}, {-0.5, 0.2}}));
        SDVariable w1 = sd.var("w1dyn", Nd4j.create(new double[][]{{0.25, 0.15, 0.35}, {0.45, -0.3, 0.6}}));
        SDVariable loss = outs[0].mul(w0).sum().add(outs[1].mul(w1).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildConcatBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable x1 = sd.math().tanh(sd.var("x1Base", Nd4j.create(new double[]{0.4, -0.6})));
        SDVariable x2 = sd.math().tanh(sd.var("x2Base", Nd4j.create(new double[]{0.8, -0.3, 0.5})));
        SDVariable gradOut = sd.var("gradOutArr", Nd4j.create(new double[]{0.5, 0.7, -0.4, 0.6, 0.3}));
        SDVariable[] outs = new ConcatBp(sd, 0, x1, x2, gradOut).outputVariables();
        SDVariable w0 = sd.var("w0Arr", Nd4j.create(new double[]{0.3, 0.9}));
        SDVariable w1 = sd.var("w1Arr", Nd4j.create(new double[]{-0.5, 0.2, 0.4}));
        SDVariable loss = outs[0].mul(w0).sum().add(outs[1].mul(w1).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMergeAvgBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable x1 = sd.math().tanh(sd.var("x1Base", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3})));
        SDVariable x2 = sd.math().tanh(sd.var("x2Base", Nd4j.create(new double[]{0.7, 1.3, -0.6, 2.1})));
        SDVariable x3 = sd.math().tanh(sd.var("x3Base", Nd4j.create(new double[]{-0.2, 0.9, 1.1, -0.8})));
        SDVariable gradOut = sd.var("gradOutArr", Nd4j.create(new double[]{0.5, 0.7, -0.4, 0.6}));
        SDVariable[] outs = new MergeAvgBp(sd, new SDVariable[]{x1, x2, x3}, gradOut).outputVariables();
        SDVariable w1 = sd.var("w1Arr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2}));
        SDVariable w2 = sd.var("w2Arr", Nd4j.create(new double[]{0.25, 0.15, 0.35, 0.45}));
        SDVariable w3 = sd.var("w3Arr", Nd4j.create(new double[]{-0.3, 0.6, 0.1, -0.2}));
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildMergeMaxBpArrayInput() {
        SameDiff sd = SameDiff.create();
        // tanh is strictly increasing, so the per-position argmax winner is unchanged from
        // buildMergeMaxBp's already-distinct values - no new ties are introduced.
        SDVariable x1 = sd.math().tanh(sd.var("x1Base", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3})));
        SDVariable x2 = sd.math().tanh(sd.var("x2Base", Nd4j.create(new double[]{0.1, 1.3, -0.9, 2.1})));
        SDVariable x3 = sd.math().tanh(sd.var("x3Base", Nd4j.create(new double[]{-0.5, 0.2, 1.5, 0.9})));
        SDVariable gradOut = sd.var("gradOutArr", Nd4j.create(new double[]{0.5, 0.7, -0.4, 0.6}));
        SDVariable[] outs = new MergeMaxBp(sd, new SDVariable[]{x1, x2, x3}, gradOut).outputVariables();
        SDVariable w1 = sd.var("w1Arr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2}));
        SDVariable w2 = sd.var("w2Arr", Nd4j.create(new double[]{0.25, 0.15, 0.35, 0.45}));
        SDVariable w3 = sd.var("w3Arr", Nd4j.create(new double[]{-0.3, 0.6, 0.1, -0.2}));
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSliceBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.math().tanh(sd.var("inBase", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3})));
        SDVariable gradient = sd.var("gradientArr", Nd4j.create(new double[]{0.5, 0.7}));
        SDVariable out = new SliceBp(sd, in, gradient, new int[]{1}, new int[]{2}).outputVariable();
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildStridedSliceBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.math().tanh(sd.var("inBase", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3})));
        SDVariable gradient = sd.var("gradientArr", Nd4j.create(new double[]{0.5, -0.3}));
        SDVariable out = new StridedSliceBp(sd, in, gradient, new long[]{1}, new long[]{4}, new long[]{2},
                0, 0, 0, 0, 0).outputVariable();
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildTileBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.math().tanh(sd.var("inBase", Nd4j.create(new double[]{0.4, -0.6, 0.3})));
        SDVariable gradient = sd.var("gradientArr", Nd4j.create(new double[]{0.5, 0.7, -0.4, 0.6, 0.3, -0.2}));
        SDVariable out = new TileBp(sd, in, gradient, new long[]{2}).outputVariable();
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSegmentSumBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.math().tanh(sd.var("dataBase", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3, 0.5})));
        SDVariable segmentIds = sd.var("segmentIdsArr", Nd4j.createFromArray(0, 0, 1, 1, 2));
        SDVariable gradient = sd.var("gradientArr", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new SegmentSumBp(sd, data, segmentIds, gradient).outputVariables()[0];
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSegmentMeanBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.math().tanh(sd.var("dataBase", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3, 0.5})));
        SDVariable segmentIds = sd.var("segmentIdsArr", Nd4j.createFromArray(0, 0, 1, 1, 2));
        SDVariable gradient = sd.var("gradientArr", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new SegmentMeanBp(sd, data, segmentIds, gradient).outputVariables()[0];
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSegmentMinBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.math().tanh(sd.var("dataBase", Nd4j.create(new double[]{0.6, -0.4, 0.9, -0.3, 0.2})));
        SDVariable segmentIds = sd.var("segmentIdsArr", Nd4j.createFromArray(0, 0, 1, 1, 2));
        SDVariable gradient = sd.var("gradientArr", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new SegmentMinBp(sd, data, segmentIds, gradient).outputVariables()[0];
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSegmentMaxBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.math().tanh(sd.var("dataBase", Nd4j.create(new double[]{0.6, -0.4, 0.9, -0.3, 0.2})));
        SDVariable segmentIds = sd.var("segmentIdsArr", Nd4j.createFromArray(0, 0, 1, 1, 2));
        SDVariable gradient = sd.var("gradientArr", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new SegmentMaxBp(sd, data, segmentIds, gradient).outputVariables()[0];
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSegmentProdBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.math().tanh(sd.var("dataBase", Nd4j.create(new double[]{0.6, -0.4, 0.9, -0.3, 1.2})));
        SDVariable segmentIds = sd.var("segmentIdsArr", Nd4j.createFromArray(0, 0, 1, 1, 2));
        SDVariable gradient = sd.var("gradientArr", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new SegmentProdBp(sd, data, segmentIds, gradient).outputVariables()[0];
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUnsortedSegmentSumBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.math().tanh(sd.var("dataBase", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3, 0.5})));
        SDVariable segmentIds = sd.var("segmentIdsArr", Nd4j.createFromArray(2, 0, 1, 0, 2));
        SDVariable gradient = sd.var("gradientArr", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new UnsortedSegmentSumBp(sd, data, segmentIds, gradient, 3).outputVariables()[0];
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUnsortedSegmentMeanBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.math().tanh(sd.var("dataBase", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3, 0.5})));
        SDVariable segmentIds = sd.var("segmentIdsArr", Nd4j.createFromArray(2, 0, 1, 0, 2));
        SDVariable gradient = sd.var("gradientArr", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new UnsortedSegmentMeanBp(sd, data, segmentIds, gradient, 3).outputVariables()[0];
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUnsortedSegmentMinBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.math().tanh(sd.var("dataBase", Nd4j.create(new double[]{0.6, -0.4, 0.9, -0.3, 0.2})));
        SDVariable segmentIds = sd.var("segmentIdsArr", Nd4j.createFromArray(2, 0, 1, 0, 2));
        SDVariable gradient = sd.var("gradientArr", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new UnsortedSegmentMinBp(sd, data, segmentIds, gradient, 3).outputVariables()[0];
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUnsortedSegmentMaxBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.math().tanh(sd.var("dataBase", Nd4j.create(new double[]{0.6, -0.4, 0.9, -0.3, 0.2})));
        SDVariable segmentIds = sd.var("segmentIdsArr", Nd4j.createFromArray(2, 0, 1, 0, 2));
        SDVariable gradient = sd.var("gradientArr", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new UnsortedSegmentMaxBp(sd, data, segmentIds, gradient, 3).outputVariables()[0];
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUnsortedSegmentProdBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.math().tanh(sd.var("dataBase", Nd4j.create(new double[]{0.6, -0.4, 0.9, -0.3, 1.2})));
        SDVariable segmentIds = sd.var("segmentIdsArr", Nd4j.createFromArray(2, 0, 1, 0, 2));
        SDVariable gradient = sd.var("gradientArr", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new UnsortedSegmentProdBp(sd, data, segmentIds, gradient, 3).outputVariables()[0];
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildUnsortedSegmentSqrtNBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable data = sd.math().tanh(sd.var("dataBase", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3, 0.5})));
        SDVariable segmentIds = sd.var("segmentIdsArr", Nd4j.createFromArray(2, 0, 1, 0, 2));
        SDVariable gradient = sd.var("gradientArr", Nd4j.create(new double[]{0.5, 0.7, -0.4}));
        SDVariable out = new UnsortedSegmentSqrtNBp(sd, data, segmentIds, gradient, 3).outputVariables()[0];
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSegmentSoftmaxBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable logits = sd.math().tanh(sd.var("logitsBase", Nd4j.create(new double[]{0.4, -0.6, 0.8, -0.3, 0.5})));
        SDVariable segmentIds = sd.var("segmentIdsArr", Nd4j.createFromArray(0, 0, 1, 1, 2));
        SDVariable fwdOut = sd.var("fwdOutArr", Nd4j.create(new double[]{0.6, 0.4, 0.3, 0.7, 1.0}));
        SDVariable gradOut = sd.var("gradOutArr", Nd4j.create(new double[]{0.5, 0.7, -0.4, 0.6, 0.3}));
        SDVariable out = new SegmentSoftmaxBp(sd, logits, segmentIds, fwdOut, gradOut, 3).outputVariable();
        SDVariable w = sd.var("wArr", Nd4j.create(new double[]{0.3, 0.9, -0.5, 0.2, -0.4}));
        SDVariable loss = out.mul(w).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildGraphDisjointUnionBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable x0 = sd.math().tanh(sd.var("x0Base", Nd4j.create(new double[][]{{0.1, 0.2, 0.3}, {0.4, 0.5, 0.6}})));
        SDVariable x1 = sd.math().tanh(sd.var("x1Base", Nd4j.create(new double[][]{{0.7, 0.8, 0.9}, {1.0, 1.1, 1.2}, {1.3, 1.4, 1.5}})));
        SDVariable vals0 = sd.var("vals0Arr", Nd4j.create(new double[]{0.1, 0.2, 0.3, 0.4}));
        SDVariable vals1 = sd.var("vals1Arr", Nd4j.create(new double[]{0.5, 0.6, 0.7, 0.8, 0.9}));
        SDVariable colIdx0 = sd.var("colIdx0Arr", Nd4j.createFromArray(0, 1, 0, 1));
        SDVariable colIdx1 = sd.var("colIdx1Arr", Nd4j.createFromArray(0, 1, 2, 0, 1));
        SDVariable rowPtr0 = sd.var("rowPtr0Arr", Nd4j.createFromArray(0, 2, 4));
        SDVariable rowPtr1 = sd.var("rowPtr1Arr", Nd4j.createFromArray(0, 2, 3, 5));
        SDVariable dXCombined = sd.var("dXCombinedArr", Nd4j.create(new double[][]{
                {0.1, -0.2, 0.3}, {-0.4, 0.5, -0.6}, {0.7, -0.8, 0.9}, {-1.0, 1.1, -1.2}, {1.3, -1.4, 1.5}
        }));
        SDVariable dValsCombined = sd.var("dValsCombinedArr", Nd4j.create(new double[]{
                0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8, -0.9, 1.0
        }));

        SDVariable[] outs = new GraphDisjointUnionBp(sd,
                new SDVariable[]{x0, x1}, new SDVariable[]{vals0, vals1},
                new SDVariable[]{colIdx0, colIdx1}, new SDVariable[]{rowPtr0, rowPtr1},
                dXCombined, dValsCombined).outputVariables();

        SDVariable wx0 = sd.var("wx0Arr", Nd4j.create(new double[][]{{0.3, 0.9, -0.5}, {0.2, -0.4, 0.6}}));
        SDVariable wx1 = sd.var("wx1Arr", Nd4j.create(new double[][]{{-0.3, 0.6, 0.1}, {-0.2, 0.4, -0.5}, {0.3, -0.2, 0.5}}));
        SDVariable wv0 = sd.var("wv0Arr", Nd4j.create(new double[]{0.4, -0.3, 0.5, -0.6}));
        SDVariable wv1 = sd.var("wv1Arr", Nd4j.create(new double[]{0.3, -0.4, 0.6, -0.5, 0.2}));

        SDVariable loss = outs[0].mul(wx0).sum()
                .add(outs[1].mul(wx1).sum())
                .add(outs[2].mul(wv0).sum())
                .add(outs[3].mul(wv1).sum());
        loss.markAsLoss();
        return sd;
    }
}
