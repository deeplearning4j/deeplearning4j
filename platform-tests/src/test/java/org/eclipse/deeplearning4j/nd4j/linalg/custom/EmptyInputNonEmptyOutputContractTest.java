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
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.linalg.custom;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.same.Max;
import org.nd4j.linalg.api.ops.impl.reduce.same.Min;
import org.nd4j.linalg.api.ops.impl.reduce.same.Prod;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.api.ops.impl.summarystats.StandardDeviation;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression coverage for the DeclarableOp.cpp EMPTY_SKIP contract.
 *
 * DeclarableOp's default emptyHandling() is EMPTY_SKIP: whenever ANY input is
 * empty, the op's kernel body is skipped entirely. That is only safe when every
 * output is ALSO empty (TF semantics: op(x, empty) -> empty, nothing to write).
 * It is NOT safe for ops like size/rank/shape_of/size_at, or full reductions,
 * whose output is a non-empty scalar (or shape vector) even when the input is
 * empty -- skipping those left the output holding whatever a *reused* buffer
 * previously contained instead of the op's defined empty-input result. A fresh
 * allocation is zero-filled, which hides the bug unless the output buffer is
 * deliberately reused/pre-filled first -- exactly what this test does.
 *
 * This is independent of DSP (no SameDiff graph, no plan compiler/executor):
 * every op below is executed directly via the plain custom-op / legacy-op
 * execution path, with the output array pre-filled with a sentinel value (7)
 * before execution, so a "did nothing" bug would be caught instead of hidden
 * by a zero-initialized buffer.
 */
@Slf4j
@NativeTag
@Tag(TagNames.FULL_CI)
public class EmptyInputNonEmptyOutputContractTest extends BaseNd4jTestWithBackends {

    private static final long SENTINEL = 7L;

    @Override
    public char ordering() {
        return 'c';
    }

    /**
     * size(empty [0,4]) must write 0, not leave the sentinel the output buffer
     * previously held.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSizeOnEmptyInputWritesZero(Nd4jBackend backend) {
        INDArray in = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray out = Nd4j.scalar(DataType.LONG, SENTINEL);

        Nd4j.exec(DynamicCustomOp.builder("size")
                .addInputs(in)
                .addOutputs(out)
                .build());

        assertEquals(0L, out.getLong(0), "size(empty) must be 0, not the stale sentinel");
    }

    /**
     * rank(empty [0,4]) must write 2 (the input's rank), not leave the sentinel.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRankOnEmptyInputWritesInputRank(Nd4jBackend backend) {
        INDArray in = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray out = Nd4j.scalar(DataType.LONG, SENTINEL);

        Nd4j.exec(DynamicCustomOp.builder("rank")
                .addInputs(in)
                .addOutputs(out)
                .build());

        assertEquals(2L, out.getLong(0), "rank(empty [0,4]) must be 2, not the stale sentinel");
    }

    /**
     * shape_of(empty [0,4]) must write the input's shape [0,4], not leave the
     * sentinel in either position.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testShapeOfOnEmptyInputWritesInputShape(Nd4jBackend backend) {
        INDArray in = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray out = Nd4j.create(DataType.LONG, 2).assign(SENTINEL);

        Nd4j.exec(DynamicCustomOp.builder("shape_of")
                .addInputs(in)
                .addOutputs(out)
                .build());

        assertEquals(0L, out.getLong(0), "shape_of(empty [0,4])[0] must be 0, not the stale sentinel");
        assertEquals(4L, out.getLong(1), "shape_of(empty [0,4])[1] must be 4, not the stale sentinel");
    }

    /**
     * size_at(empty [0,4], dim=1) must write 4 (the non-empty dimension's size),
     * not leave the sentinel. Deliberately picks the non-empty dimension so a
     * "did nothing" bug can't coincidentally look correct.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSizeAtOnEmptyInputWritesDimSize(Nd4jBackend backend) {
        INDArray in = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray out = Nd4j.scalar(DataType.LONG, SENTINEL);

        Nd4j.exec(DynamicCustomOp.builder("size_at")
                .addInputs(in)
                .addOutputs(out)
                .addIntegerArguments(1)
                .build());

        assertEquals(4L, out.getLong(0), "size_at(empty [0,4], 1) must be 4, not the stale sentinel");
    }

    /**
     * Legacy (opNum-based) full-reduction Sum over an empty input must write
     * the sum identity 0, not leave the sentinel. This is the same wrapper
     * (LegacyReduceSameOp) and kernel family (loops/{cpu,cuda}/reduce/reduce_same)
     * that DspDynamicOutputSizeTest exercises through a DSP plan slot; this test
     * reaches the same contract directly, independent of DSP.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLegacySumOnEmptyInputWritesZero(Nd4jBackend backend) {
        INDArray x = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray z = Nd4j.scalar(DataType.FLOAT, (double) SENTINEL);

        Nd4j.exec(new Sum(x, z));

        assertEquals(0.0, z.getDouble(0), 1e-6, "sum(empty) must be 0, not the stale sentinel");
    }

    /**
     * Legacy (opNum-based) full-reduction Max over an empty input must write
     * the Max reduction identity, not leave the sentinel. For float that identity is
     * -infinity (ops.h DECLARE_REDUCE_OP(Max, ..., -infinityOrMax<X>()), matching TF reduce_max).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLegacyMaxOnEmptyInputWritesIdentity(Nd4jBackend backend) {
        INDArray x = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray z = Nd4j.scalar(DataType.FLOAT, (double) SENTINEL);

        Nd4j.exec(new Max(x, z));

        assertEquals(Float.NEGATIVE_INFINITY, z.getFloat(0),
                "max(empty) must be the Max reduction identity (-inf), not the stale sentinel");
    }

    /**
     * Legacy (opNum-based) full-reduction Min over an empty input must write
     * the Min reduction identity, not leave the sentinel. For float that identity is
     * +infinity (ops.h DECLARE_REDUCE_OP(Min, ..., infinityOrMax<X>())).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLegacyMinOnEmptyInputWritesIdentity(Nd4jBackend backend) {
        INDArray x = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray z = Nd4j.scalar(DataType.FLOAT, (double) SENTINEL);

        Nd4j.exec(new Min(x, z));

        assertEquals(Float.POSITIVE_INFINITY, z.getFloat(0),
                "min(empty) must be the Min reduction identity (+inf), not the stale sentinel");
    }

    /**
     * Legacy (opNum-based) full-reduction Prod over an empty input must write
     * the Prod reduction identity 1 (numpy-compat empty-product convention;
     * ops.h DECLARE_REDUCE_OP(Prod, ..., static_cast<X>(1))), not leave the sentinel.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLegacyProdOnEmptyInputWritesIdentity(Nd4jBackend backend) {
        INDArray x = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray z = Nd4j.scalar(DataType.FLOAT, (double) SENTINEL);

        Nd4j.exec(new Prod(x, z));

        assertEquals(1.0, z.getDouble(0), 1e-6,
                "prod(empty) must be the Prod reduction identity (1), not the stale sentinel");
    }

    /**
     * Partial (non-full) reduction case: Max over a [0,4] input reduced ONLY along
     * axis 0 (the zero-length axis), keepDims=false. Every one of the 4 remaining
     * (non-reduced) output positions reduces an empty length-0 slice along axis 0,
     * so every output element must independently be the Max identity (-inf), not
     * the stale sentinel. This exercises the dimension/TAD-ish dispatch path
     * (execReduceSame2) rather than the full-reduction scalar path (execReduceSame)
     * that the full-reduction tests above exercise.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLegacyMaxOnEmptyInputPartialReductionKeepDimsFalseWritesIdentity(Nd4jBackend backend) {
        INDArray x = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray z = Nd4j.create(DataType.FLOAT, 4).assign(SENTINEL);

        Nd4j.exec(new Max(x, z, false, 0));

        for (int i = 0; i < 4; i++) {
            assertEquals(Float.NEGATIVE_INFINITY, z.getFloat(i),
                    "max(empty [0,4], axis=0, keepDims=false)[" + i + "] must be the Max reduction identity (-inf), not the stale sentinel");
        }
    }

    /**
     * Same as above but with keepDims=true: output keeps the reduced axis as a
     * size-1 dimension ([1,4] instead of [4]), still filled entirely with the Max
     * identity (-inf), not the stale sentinel.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLegacyMaxOnEmptyInputPartialReductionKeepDimsTrueWritesIdentity(Nd4jBackend backend) {
        INDArray x = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray z = Nd4j.create(DataType.FLOAT, 1, 4).assign(SENTINEL);

        Nd4j.exec(new Max(x, z, true, 0));

        for (int i = 0; i < 4; i++) {
            assertEquals(Float.NEGATIVE_INFINITY, z.getFloat(0, i),
                    "max(empty [0,4], axis=0, keepDims=true)[0][" + i + "] must be the Max reduction identity (-inf), not the stale sentinel");
        }
    }

    /**
     * CUSTOM_OP reduce_stdev (libnd4j/include/ops/declarable/generic/reduce/reduceStDev.cpp)
     * full-reduce over an empty input must write NaN, not the reduce_prod-style
     * "assign(1)" shortcut that used to live there (a copy-paste of reduce_prod's
     * numpy-compat empty-product identity, which does not apply to std/var: an
     * empty sample has no variance, so the only correct result is NaN). Also not
     * the stale sentinel.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceStdevCustomOpOnEmptyInputFullReduceWritesNaN(Nd4jBackend backend) {
        INDArray in = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray out = Nd4j.scalar(DataType.FLOAT, (double) SENTINEL);

        Nd4j.exec(DynamicCustomOp.builder("reduce_stdev")
                .addInputs(in)
                .addOutputs(out)
                .build());

        assertTrue(Double.isNaN(out.getDouble(0)), "reduce_stdev(empty) must be NaN, not the stale sentinel");
    }

    /**
     * Same CUSTOM_OP, partial reduction along the zero-length axis (axis=0),
     * keepDims=false: every one of the 4 remaining output positions reduces an
     * empty length-0 slice, so every position must independently be NaN.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceStdevCustomOpOnEmptyInputPartialReductionKeepDimsFalseWritesNaN(Nd4jBackend backend) {
        INDArray in = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray out = Nd4j.create(DataType.FLOAT, 4).assign(SENTINEL);

        Nd4j.exec(DynamicCustomOp.builder("reduce_stdev")
                .addInputs(in)
                .addOutputs(out)
                .addIntegerArguments(0)
                .build());

        for (int i = 0; i < 4; i++) {
            assertTrue(Double.isNaN(out.getDouble(i)),
                    "reduce_stdev(empty [0,4], axis=0, keepDims=false)[" + i + "] must be NaN, not the stale sentinel");
        }
    }

    /**
     * Same as above but keepDims=true: output keeps the reduced axis as a
     * size-1 dimension ([1,4] instead of [4]), still filled entirely with NaN.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceStdevCustomOpOnEmptyInputPartialReductionKeepDimsTrueWritesNaN(Nd4jBackend backend) {
        INDArray in = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray out = Nd4j.create(DataType.FLOAT, 1, 4).assign(SENTINEL);

        Nd4j.exec(DynamicCustomOp.builder("reduce_stdev")
                .addInputs(in)
                .addOutputs(out)
                .addIntegerArguments(0)
                .addBooleanArguments(true)
                .build());

        for (int i = 0; i < 4; i++) {
            assertTrue(Double.isNaN(out.getDouble(0, i)),
                    "reduce_stdev(empty [0,4], axis=0, keepDims=true)[0][" + i + "] must be NaN, not the stale sentinel");
        }
    }

    /**
     * CUSTOM_OP reduce_variance (libnd4j/include/ops/declarable/generic/reduce/reduceVariance.cpp)
     * full-reduce over an empty input must write NaN, not the stale sentinel.
     * reduce_variance never had the reduce_prod-style shortcut, but it shares
     * the SummaryStatsData accumulator (loops/summarystatsreduce.h) with
     * reduce_stdev, so this confirms the two stay in agreement.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceVarianceCustomOpOnEmptyInputFullReduceWritesNaN(Nd4jBackend backend) {
        INDArray in = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray out = Nd4j.scalar(DataType.FLOAT, (double) SENTINEL);

        Nd4j.exec(DynamicCustomOp.builder("reduce_variance")
                .addInputs(in)
                .addOutputs(out)
                .build());

        assertTrue(Double.isNaN(out.getDouble(0)), "reduce_variance(empty) must be NaN, not the stale sentinel");
    }

    /**
     * Same CUSTOM_OP, partial reduction along the zero-length axis (axis=0),
     * keepDims=false: every one of the 4 remaining output positions must be NaN.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceVarianceCustomOpOnEmptyInputPartialReductionKeepDimsFalseWritesNaN(Nd4jBackend backend) {
        INDArray in = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray out = Nd4j.create(DataType.FLOAT, 4).assign(SENTINEL);

        Nd4j.exec(DynamicCustomOp.builder("reduce_variance")
                .addInputs(in)
                .addOutputs(out)
                .addIntegerArguments(0)
                .build());

        for (int i = 0; i < 4; i++) {
            assertTrue(Double.isNaN(out.getDouble(i)),
                    "reduce_variance(empty [0,4], axis=0, keepDims=false)[" + i + "] must be NaN, not the stale sentinel");
        }
    }

    /**
     * Same as above but keepDims=true: output shape [1,4], still all NaN.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceVarianceCustomOpOnEmptyInputPartialReductionKeepDimsTrueWritesNaN(Nd4jBackend backend) {
        INDArray in = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray out = Nd4j.create(DataType.FLOAT, 1, 4).assign(SENTINEL);

        Nd4j.exec(DynamicCustomOp.builder("reduce_variance")
                .addInputs(in)
                .addOutputs(out)
                .addIntegerArguments(0)
                .addBooleanArguments(true)
                .build());

        for (int i = 0; i < 4; i++) {
            assertTrue(Double.isNaN(out.getDouble(0, i)),
                    "reduce_variance(empty [0,4], axis=0, keepDims=true)[0][" + i + "] must be NaN, not the stale sentinel");
        }
    }

    /**
     * Legacy (opNum-based, Type.SUMMARYSTATS) full-reduction std over an empty
     * input must also write NaN. This is the "legacy SummaryStats path" that
     * backs Nd4j.std()/varianceAlongDimension: it shares the exact same
     * SummaryStatsData/SummaryStatsReduce machinery (loops/summarystatsreduce.h,
     * loops/cpu/summarystatsreduce.cpp) as the reduce_stdev CUSTOM_OP above, so
     * this confirms the two paths agree now that the shared n==0 identity is NaN.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLegacyStdOnEmptyInputFullReduceWritesNaN(Nd4jBackend backend) {
        INDArray x = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray z = Nd4j.scalar(DataType.FLOAT, (double) SENTINEL);

        Nd4j.exec(new StandardDeviation(x, z, false));

        assertTrue(Double.isNaN(z.getDouble(0)), "std(empty) must be NaN, not the stale sentinel");
    }

    /**
     * Legacy (opNum-based, Type.SUMMARYSTATS) full-reduction variance over an
     * empty input must also write NaN, agreeing with the CUSTOM_OP and the
     * legacy std path above (same shared accumulator).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLegacyVarianceOnEmptyInputFullReduceWritesNaN(Nd4jBackend backend) {
        INDArray x = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray z = Nd4j.scalar(DataType.FLOAT, (double) SENTINEL);

        Nd4j.exec(new Variance(x, z, false));

        assertTrue(Double.isNaN(z.getDouble(0)), "variance(empty) must be NaN, not the stale sentinel");
    }

    /**
     * Legacy (opNum-based, Type.SUMMARYSTATS) PARTIAL (non-full) reduction std over
     * an empty input, along the zero-length axis (axis=0), keepDims=false. This is
     * the regression case for the "Cannot create TADs for empty array" bug:
     * LegacyStatsOp::validateAndExecute (ops/declarable/impl/LegacyStatsOp.cpp) used
     * to call ConstantTadHelper::tadForDimensions unconditionally whenever iArgs
     * encoded any dimensions (i.e. whenever this isn't the plain scalar overload),
     * and that helper throws for ANY empty input -- so this call used to throw
     * instead of reaching the NaN identity. Every one of the 4 output positions
     * must independently be NaN, not the stale sentinel.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLegacyStdOnEmptyInputPartialReductionKeepDimsFalseWritesNaN(Nd4jBackend backend) {
        INDArray x = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray z = Nd4j.create(DataType.FLOAT, 4).assign(SENTINEL);

        Nd4j.exec(new StandardDeviation(x, z, false, false, new long[]{0}));

        for (int i = 0; i < 4; i++) {
            assertTrue(Double.isNaN(z.getFloat(i)),
                    "std(empty [0,4], axis=0, keepDims=false)[" + i + "] must be NaN, not the stale sentinel");
        }
    }

    /**
     * Same as above but keepDims=true: output keeps the reduced axis as a size-1
     * dimension ([1,4] instead of [4]), still filled entirely with NaN.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLegacyStdOnEmptyInputPartialReductionKeepDimsTrueWritesNaN(Nd4jBackend backend) {
        INDArray x = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray z = Nd4j.create(DataType.FLOAT, 1, 4).assign(SENTINEL);

        Nd4j.exec(new StandardDeviation(x, z, false, true, new long[]{0}));

        for (int i = 0; i < 4; i++) {
            assertTrue(Double.isNaN(z.getFloat(0, i)),
                    "std(empty [0,4], axis=0, keepDims=true)[0][" + i + "] must be NaN, not the stale sentinel");
        }
    }

    /**
     * Same regression, legacy variance: partial reduction along the zero-length
     * axis (axis=0), keepDims=false. Agrees with the legacy std case above and the
     * reduce_variance CUSTOM_OP case further up, since all three share the same
     * SummaryStatsData/SummaryStatsReduce n==0 identity.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLegacyVarianceOnEmptyInputPartialReductionKeepDimsFalseWritesNaN(Nd4jBackend backend) {
        INDArray x = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray z = Nd4j.create(DataType.FLOAT, 4).assign(SENTINEL);

        Nd4j.exec(new Variance(x, z, false, false, 0));

        for (int i = 0; i < 4; i++) {
            assertTrue(Double.isNaN(z.getFloat(i)),
                    "variance(empty [0,4], axis=0, keepDims=false)[" + i + "] must be NaN, not the stale sentinel");
        }
    }

    /**
     * Same as above but keepDims=true: output shape [1,4], still all NaN.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLegacyVarianceOnEmptyInputPartialReductionKeepDimsTrueWritesNaN(Nd4jBackend backend) {
        INDArray x = Nd4j.emptyWithShape(new long[]{0, 4}, DataType.FLOAT);
        INDArray z = Nd4j.create(DataType.FLOAT, 1, 4).assign(SENTINEL);

        Nd4j.exec(new Variance(x, z, false, true, 0));

        for (int i = 0; i < 4; i++) {
            assertTrue(Double.isNaN(z.getFloat(0, i)),
                    "variance(empty [0,4], axis=0, keepDims=true)[0][" + i + "] must be NaN, not the stale sentinel");
        }
    }

    /**
     * Distinct from every test above: here the DATA input is non-empty, but the
     * AXES input (INPUT_VARIABLE(1), i.e. block.width() > 1) is itself an empty
     * (0-length) INT vector. reduceStDev.cpp/reduceVariance.cpp used to special-case
     * this ("TF semantics: empty axis input means no reduction" -> output.assign(input))
     * in both the op body and the shape fn; that guard has been removed from both
     * ops (matching the same removal already done in reduce_sum/reduce_max/reduce_min/
     * reduce_prod) so that, at the native level, an empty axes tensor and an empty
     * IArguments list mean the same thing: reduce ALL dimensions. TF's actual
     * "no reduction on explicit empty axis" semantic is now resolved one layer up,
     * at import time (TensorflowReduceOps.kt emits sd.identity() instead of calling
     * the op with an empty axis tensor) -- reduceMean.cpp and reduce_logsumexp.cpp
     * were NOT touched and still keep the old in-op guard.
     *
     * This checks reduce_stdev and reduce_variance stay in agreement now that they
     * both fall through to "reduce all dimensions": stdev(x, emptyAxes) must equal
     * sqrt(variance(x, emptyAxes)), with matching (scalar) output shape.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testReduceStdevEqualsSqrtReduceVarianceWithEmptyAxesVector(Nd4jBackend backend) {
        INDArray x = Nd4j.linspace(1, 6, 6, DataType.FLOAT).reshape(2, 3);
        INDArray emptyAxes = Nd4j.empty(DataType.INT);

        INDArray stdevOut = Nd4j.scalar(DataType.FLOAT, (double) SENTINEL);
        INDArray varianceOut = Nd4j.scalar(DataType.FLOAT, (double) SENTINEL);

        Nd4j.exec(DynamicCustomOp.builder("reduce_stdev")
                .addInputs(x, emptyAxes)
                .addOutputs(stdevOut)
                .build());
        Nd4j.exec(DynamicCustomOp.builder("reduce_variance")
                .addInputs(x, emptyAxes)
                .addOutputs(varianceOut)
                .build());

        assertArrayEquals(stdevOut.shape(), varianceOut.shape(),
                "reduce_stdev and reduce_variance with an empty axes vector must produce the same output shape");
        assertEquals(Math.sqrt(varianceOut.getDouble(0)), stdevOut.getDouble(0), 1e-5,
                "reduce_stdev(x, emptyAxes) must equal sqrt(reduce_variance(x, emptyAxes))");
    }
}
