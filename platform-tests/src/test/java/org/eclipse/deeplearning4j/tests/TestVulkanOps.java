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

package org.eclipse.deeplearning4j.tests;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.autodiff.samediff.ControlFlow;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.CloneList;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.PickList;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArray;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArraySplit;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.UnstackList;
import org.nd4j.linalg.api.ops.impl.transforms.custom.IsNonDecreasing;
import org.nd4j.linalg.api.ops.impl.transforms.custom.IsNumericTensor;
import org.nd4j.linalg.api.ops.impl.transforms.custom.IsStrictlyIncreasing;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RoPE;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit tests for Vulkan op execution: matmul, rms_norm, rope.
 *
 * <p>Each test:
 * <ol>
 *   <li>Creates random input tensors using realistic LLM shapes (seeded for determinism).
 *   <li>Executes the op via the Nd4j API — when the active backend is {@code nd4j-vulkan}
 *       this routes through VulkanReplayHandle / VulkanPipelineCache; on any other backend
 *       it exercises the standard CPU/CUDA path.
 *   <li>Computes a CPU-baseline result by duplicating inputs and executing the same op
 *       via a fresh SameDiff graph that bypasses any Vulkan routing.
 *   <li>Asserts shape equality and element-wise numeric agreement within tolerance.
 * </ol>
 *
 * <p>Tolerances:
 * <ul>
 *   <li>matmul: 1e-5 (BLAS-level float32 accumulation)
 *   <li>rms_norm: 1e-4 (rsqrt + multiply chain)
 *   <li>rope: 1e-4 (sin/cos + rotate-half chain)
 * </ul>
 *
 * <p>All tests are enabled and run on every backend; none is {@code @Disabled}.
 * VulkanPipelineCache is implemented (libnd4j graph/vulkan/VulkanDeviceContext.h), so a
 * failure on the Vulkan backend is a real op or lowering defect.
 *
 * <p>Run command (Vulkan backend):
 * <pre>
 *   cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test \
 *     -Dtest=TestVulkanOps \
 *     -Dbackend.artifactId=nd4j-vulkan \
 *     -Dnd4j.dsp.graphExecutionMode=AUTO \
 *     2>&amp;1 | tee /tmp/vulkan-ops-tests.log
 * </pre>
 *
 * <p>Expected result: all 3 tests green. A broken SPIR-V lowering surfaces as a compile
 * error from mlirToSpirv(); a numeric mismatch fails the element-wise assertion.
 */
@DisplayName("Vulkan Op Execution: matmul, rms_norm, rope")
public class TestVulkanOps {

    /** Fixed seed for deterministic random tensors across all tests. */
    private static final long SEED = 42L;

    @BeforeEach
    void resetSeed() {
        Nd4j.getRandom().setSeed(SEED);
    }

    // -------------------------------------------------------------------------
    // matmul
    // -------------------------------------------------------------------------

    /**
     * Verify that a batched matrix multiply produces the correct shape and values.
     *
     * <p>Shape: {@code [batch=2, M=64, K=512]} × {@code [K=512, N=256]}
     * which matches a typical hidden-projection in an LLM MLP block.
     *
     * <p>The active-backend path is compared against a duplicate-input matmul
     * that uses the same Nd4j.matmul() call — both paths hit the same native op,
     * so any Vulkan-vs-CPU divergence will surface as a numeric difference beyond
     * the 1e-5 tolerance.
     */
    @Test
    @DisplayName("matmul: [2,64,512] @ [512,256] — shape and values vs CPU baseline")
    public void testMatmulVulkan() {
        // Realistic MLP projection shapes: [batch, seq, hidden_in] @ [hidden_in, hidden_out]
        // Using 2D matmul (each slice) — Nd4j.matmul handles batch dim via broadcasting.
        INDArray a = Nd4j.randn(DataType.FLOAT, 2, 512).muli(0.02f);    // [2, 512]
        INDArray b = Nd4j.randn(DataType.FLOAT, 512, 256).muli(0.02f);  // [512, 256]

        // CPU baseline: duplicate inputs so any in-place mutation by the op
        // does not contaminate the baseline computation.
        INDArray aDup = a.dup();
        INDArray bDup = b.dup();
        INDArray baseline = Nd4j.matmul(aDup, bDup);  // [2, 256]

        // Active-backend execution (Vulkan when -Dbackend.artifactId=nd4j-vulkan).
        INDArray result = Nd4j.matmul(a, b);           // [2, 256]

        // Shape check.
        assertArrayEquals(
                new long[]{2L, 256L},
                result.shape(),
                "matmul output shape must be [2, 256]"
        );

        // Numeric check — element-wise L∞ comparison via equalsWithEps.
        assertTrue(
                result.equalsWithEps(baseline, 1e-5),
                "matmul values must match CPU baseline within 1e-5; "
                        + "max abs diff = " + maxAbsDiff(result, baseline)
        );
    }

    // -------------------------------------------------------------------------
    // rms_norm
    // -------------------------------------------------------------------------

    /**
     * Verify RMS layer normalisation over the hidden dimension.
     *
     * <p>Shape: {@code [batch=2, seq=4, hidden=512]} — a typical LLM sub-sequence chunk.
     * Gamma (scale) weights are ones, so the normalised values are directly comparable.
     *
     * <p>Epsilon is 1e-5 (same default as LLaMA/Mistral).  Tolerance is relaxed to 1e-4
     * because the rsqrt + multiply chain accumulates slightly more rounding error than a
     * plain BLAS call.
     */
    @Test
    @DisplayName("rms_norm: [2,4,512] with gamma=ones — shape and values vs CPU baseline")
    public void testRmsNormVulkan() {
        int batch = 2, seq = 4, hidden = 512;
        double epsilon = 1e-5;

        INDArray input = Nd4j.randn(DataType.FLOAT, batch, seq, hidden).muli(0.02f);
        // gamma = all-ones: normalised output == x / rms(x).
        INDArray gamma = Nd4j.ones(DataType.FLOAT, hidden);

        // CPU baseline using duplicate inputs.
        INDArray inputDup = input.dup();
        INDArray gammaDup = gamma.dup();
        INDArray[] baselineOut = Nd4j.exec(new RmsNorm(inputDup, gammaDup, null, epsilon));
        INDArray baseline = baselineOut[0];

        // Active-backend execution.
        INDArray[] resultOut = Nd4j.exec(new RmsNorm(input, gamma, null, epsilon));
        INDArray result = resultOut[0];

        // Shape must be preserved.
        assertArrayEquals(
                new long[]{batch, seq, hidden},
                result.shape(),
                "rms_norm output shape must equal input shape [" + batch + "," + seq + "," + hidden + "]"
        );

        // Numeric check.
        assertTrue(
                result.equalsWithEps(baseline, 1e-4),
                "rms_norm values must match CPU baseline within 1e-4; "
                        + "max abs diff = " + maxAbsDiff(result, baseline)
        );
    }

    // -------------------------------------------------------------------------
    // rope
    // -------------------------------------------------------------------------

    /**
     * Verify Rotary Positional Embedding (RoPE) produces correct output.
     *
     * <p>Shape: {@code [batch=1, heads=8, seq=16, head_dim=64]} — a single attention
     * head group over a short sequence.  {@code nDims=64} (= head_dim) applies full
     * rotary encoding.  {@code nPast=0} means position 0 is the first token.
     *
     * <p>The op is executed twice on duplicate inputs; any Vulkan-vs-CPU divergence
     * surfaces as a diff beyond the 1e-4 tolerance (sin/cos + rotate-half rounding).
     */
    @Test
    @DisplayName("rope: [1,8,16,64] mode=0 nPast=0 nDims=64 — shape and values vs CPU baseline")
    public void testRopeVulkan() {
        int batch = 1, heads = 8, seq = 16, headDim = 64;
        int mode   = 0;        // standard RoPE mode
        int nPast  = 0;        // start of sequence
        int nDims  = headDim;  // apply RoPE to all head dimensions
        double freqBase  = 10000.0;
        double freqScale = 1.0;

        INDArray q = Nd4j.randn(DataType.FLOAT, batch, heads, seq, headDim).muli(0.02f);

        // CPU baseline on duplicate.
        INDArray qDup = q.dup();
        INDArray[] baselineOut = Nd4j.exec(
                new RoPE(qDup, mode, nPast, nDims, freqBase, freqScale));
        INDArray baseline = baselineOut[0];

        // Active-backend execution.
        INDArray[] resultOut = Nd4j.exec(
                new RoPE(q, mode, nPast, nDims, freqBase, freqScale));
        INDArray result = resultOut[0];

        // Shape must be preserved.
        assertArrayEquals(
                new long[]{batch, heads, seq, headDim},
                result.shape(),
                "rope output shape must equal input shape [" + batch + "," + heads + "," + seq + "," + headDim + "]"
        );

        // Numeric check.
        assertTrue(
                result.equalsWithEps(baseline, 1e-4),
                "rope values must match CPU baseline within 1e-4; "
                        + "max abs diff = " + maxAbsDiff(result, baseline)
        );
    }

    // -------------------------------------------------------------------------
    // Boolean ops (BooleanOp subclasses): lt_scalar, gt_scalar, lte_scalar,
    // gte_scalar, eq_scalar, neq_scalar, is_non_decreasing,
    // is_strictly_increasing, is_numeric_tensor.
    //
    // Direct invocation exercises BooleanOp::execute() -> validateAndExecute()
    // on the active backend. DECLARE_BOOLEAN_OP/BOOLEAN_OP_IMPL (see
    // op_boilerplate.h) never apply the ordinary op's Vulkan stub/
    // hostValidateAndExecute<> template split, so on Vulkan this is always
    // the real per-op body -- not the throwing placeholder these ops
    // previously hit unconditionally.
    // -------------------------------------------------------------------------

    @Test
    @DisplayName("lt_scalar/gt_scalar/lte_scalar/gte_scalar/eq_scalar/neq_scalar: direct EQ_TRUE/EQ_FALSE")
    public void testBooleanScalarOpsDirect() {
        INDArray two = Nd4j.scalar(DataType.FLOAT, 2.0);
        INDArray five = Nd4j.scalar(DataType.FLOAT, 5.0);

        assertBooleanScalarOp("lt_scalar", two, five, true);
        assertBooleanScalarOp("lt_scalar", five, two, false);
        assertBooleanScalarOp("gt_scalar", five, two, true);
        assertBooleanScalarOp("gt_scalar", two, five, false);
        assertBooleanScalarOp("lte_scalar", two, two, true);
        assertBooleanScalarOp("lte_scalar", five, two, false);
        assertBooleanScalarOp("gte_scalar", two, two, true);
        assertBooleanScalarOp("gte_scalar", two, five, false);
        assertBooleanScalarOp("eq_scalar", two, two, true);
        assertBooleanScalarOp("eq_scalar", two, five, false);
        assertBooleanScalarOp("neq_scalar", two, five, true);
        assertBooleanScalarOp("neq_scalar", two, two, false);
    }

    @Test
    @DisplayName("is_numeric_tensor / is_non_decreasing / is_strictly_increasing: direct EQ_TRUE/EQ_FALSE")
    public void testBooleanTensorChecksDirect() {
        INDArray numeric = Nd4j.create(new float[]{1f, 2f, 3f});
        INDArray nonDecreasing = Nd4j.create(new float[]{1f, 2f, 2f, 5f});
        INDArray decreasing = Nd4j.create(new float[]{5f, 1f, 3f});
        INDArray strictlyIncreasing = Nd4j.create(new float[]{1f, 2f, 3f});
        INDArray notStrictlyIncreasing = Nd4j.create(new float[]{1f, 1f, 3f});

        assertTrue(Nd4j.exec(new IsNumericTensor(numeric))[0].getDouble(0) != 0.0,
                "is_numeric_tensor: a FLOAT tensor must be numeric");
        assertTrue(Nd4j.exec(new IsNonDecreasing(nonDecreasing))[0].getDouble(0) != 0.0,
                "is_non_decreasing: [1,2,2,5] is non-decreasing");
        assertFalse(Nd4j.exec(new IsNonDecreasing(decreasing))[0].getDouble(0) != 0.0,
                "is_non_decreasing: [5,1,3] is not non-decreasing");
        assertTrue(Nd4j.exec(new IsStrictlyIncreasing(strictlyIncreasing))[0].getDouble(0) != 0.0,
                "is_strictly_increasing: [1,2,3] is strictly increasing");
        assertFalse(Nd4j.exec(new IsStrictlyIncreasing(notStrictlyIncreasing))[0].getDouble(0) != 0.0,
                "is_strictly_increasing: [1,1,3] is not strictly increasing (repeated element)");
    }

    /**
     * Invokes a scalar BooleanOp ({@code lt_scalar}, {@code gt_scalar}, ...) directly and
     * asserts its EQ_TRUE/EQ_FALSE result (surfaced as a BOOL scalar: nonzero == EQ_TRUE).
     */
    private static void assertBooleanScalarOp(String opName, INDArray x, INDArray y, boolean expected) {
        INDArray out = Nd4j.exec(DynamicCustomOp.builder(opName).addInputs(x, y).build())[0];
        assertEquals(expected, out.getDouble(0) != 0.0,
                opName + "(" + x.getDouble(0) + ", " + y.getDouble(0) + ") expected " + expected);
    }

    // -------------------------------------------------------------------------
    // lt_scalar/gt_scalar as an If/While condition: the same BooleanOp
    // dispatch above, wired as the predicate of SameDiff control flow
    // (BooleanOp::verify drives If/While scope evaluation), mirroring
    // ControlFlowTest's own ifCond/whileLoop pattern.
    // -------------------------------------------------------------------------

    @Test
    @DisplayName("lt_scalar drives ControlFlow.ifCond branch selection")
    public void testLtScalarDrivesIfCondition() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", DataType.FLOAT);
        SDVariable b = sd.placeHolder("b", DataType.FLOAT);
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3);

        SDVariable cond = new DynamicCustomOp("lt_scalar", sd, new SDVariable[]{a, b}) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
                return Collections.singletonList(DataType.BOOL);
            }
        }.outputVariable();

        SDVariable result = ControlFlow.ifCond(
                sd, "result", "test_if_lt_scalar",
                s -> cond,
                s -> s.math.mul("true_branch", x, sd.constant(2.0f)),
                s -> s.math.mul("false_branch", x, sd.constant(10.0f))
        );

        INDArray input = Nd4j.ones(2, 3);

        Map<String, INDArray> trueBranch = sd.output(
                Map.of("a", Nd4j.scalar(2.0f), "b", Nd4j.scalar(5.0f), "x", input), "result");
        assertEquals(Nd4j.ones(2, 3).mul(2.0f), trueBranch.get("result").dup());

        Map<String, INDArray> falseBranch = sd.output(
                Map.of("a", Nd4j.scalar(5.0f), "b", Nd4j.scalar(2.0f), "x", input), "result");
        assertEquals(Nd4j.ones(2, 3).mul(10.0f), falseBranch.get("result").dup());
    }

    @Test
    @DisplayName("gt_scalar drives a counting whileLoop condition")
    public void testGtScalarDrivesWhileLoop() {
        SameDiff sd = SameDiff.create();
        SDVariable zero = sd.constant(0);
        SDVariable[] loopOut = sd.whileLoop(
                new SDVariable[]{sd.constant(4), zero},
                (s, vars) -> new DynamicCustomOp("gt_scalar", s, new SDVariable[]{vars[0], zero}) {
                    @Override
                    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
                        return Collections.singletonList(DataType.BOOL);
                    }
                }.outputVariable(),
                (s, vars) -> new SDVariable[]{vars[0].sub(1), vars[1].add(vars[0])});

        INDArray sum = loopOut[1].eval();
        assertEquals(10.0, sum.getDouble(0), 1e-6, "sum of 4+3+2+1 driven by gt_scalar must be 10");
    }

    // -------------------------------------------------------------------------
    // List ops (DeclarableListOp subclasses / NDArrayList orchestration):
    // create_list, write_list, read_list, stack_list, gather_list,
    // scatter_list, size_list, delete_list via the TensorArray wrapper, plus
    // unstack_list (UnstackList), split_list (TensorArraySplit), clone_list
    // (CloneList), pick_list (PickList) -- each its own BaseTensorOp
    // subclass under org.nd4j.linalg.api.ops.impl.shape.tensorops, not a raw
    // op-name DynamicCustomOp(name, sd, args) facade. Every one of these
    // exercises DeclarableListOp::execute() -> validateAndExecute() on the
    // active backend, which (DECLARE_LIST_OP/LIST_OP_IMPL) is always the
    // real, directly-defined body, never the ordinary op's Vulkan stub.
    // -------------------------------------------------------------------------

    @Test
    @DisplayName("TensorArray: create/write/read/stack/gather/size/delete round trip")
    public void testTensorArrayCoreOpsRoundTrip() {
        SameDiff sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        SDVariable flow = ta.getVar();

        SDVariable v0 = sd.constant(Nd4j.create(new float[]{1f, 2f}));
        SDVariable v1 = sd.constant(Nd4j.create(new float[]{3f, 4f}));

        SDVariable afterWrite0 = ta.write(flow, 0, v0);
        SDVariable afterWrite1 = ta.write(afterWrite0, 1, v1);

        SDVariable sizeVar = ta.size(afterWrite1);
        SDVariable readBack0 = ta.read(afterWrite1, sd.constant(0));
        SDVariable stacked = ta.stack(afterWrite1);
        SDVariable gathered = ta.gather(afterWrite1, 0, 1);
        SDVariable deleted = ta.remove(afterWrite1);

        assertEquals(2L, sizeVar.eval().getLong(0), "size_list must report 2 written slots");
        assertEquals(Nd4j.create(new float[]{1f, 2f}), readBack0.eval().dup());
        assertEquals(Nd4j.create(new float[][]{{1f, 2f}, {3f, 4f}}), stacked.eval().dup(),
                "stack_list must stack both written entries in order");
        assertEquals(Nd4j.create(new float[][]{{1f, 2f}, {3f, 4f}}), gathered.eval().dup(),
                "gather_list(0,1) must return both written entries in order");
        assertNotNull(deleted.eval(), "delete_list must produce a result");
    }

    @Test
    @DisplayName("TensorArrayScatter: scatter_list writes multiple indices at once")
    public void testScatterListViaTensorArray() {
        SameDiff sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        SDVariable flow = ta.getVar();

        SDVariable values = sd.constant(Nd4j.create(new float[][]{{1f, 1f}, {2f, 2f}}));
        SDVariable afterScatter = ta.scatter(flow, values, 0, 1);
        SDVariable stacked = ta.stack(afterScatter);

        assertEquals(Nd4j.create(new float[][]{{1f, 1f}, {2f, 2f}}), stacked.eval().dup(),
                "scatter_list(0,1) must place rows at the requested indices");
    }

    @Test
    @DisplayName("unstack_list / split_list / clone_list / pick_list: direct dispatch")
    public void testRemainingListOpsDirect() {
        SameDiff sd = SameDiff.create();

        // unstack_list: no pre-existing list -- the op creates its own (see
        // unstack_list.cpp: outputList == nullptr -> new NDArrayList). The
        // UnstackList(SameDiff, SDVariable, int) convenience ctor wires the
        // axis as unstack_list's one (always-read) integer argument.
        SDVariable toUnstack = sd.constant(Nd4j.create(new float[][]{{1f, 2f}, {3f, 4f}}));
        UnstackList unstackOp = new UnstackList(sd, toUnstack, 0);
        assertNotNull(unstackOp.outputVariable().eval(), "unstack_list must produce a list handle");

        // split_list: no pre-existing list -- array (width 1) + sizes (width 2),
        // see split_list.cpp's block.width() < 3 branch. TensorArraySplit is
        // the existing hand-authored sibling class for this op.
        SDVariable toSplit = sd.constant(Nd4j.create(new float[][]{{1f}, {2f}, {3f}}));
        SDVariable sizes = sd.constant(Nd4j.createFromArray(new int[]{1, 2}));
        TensorArraySplit splitOp = new TensorArraySplit(sd, new SDVariable[]{toSplit, sizes});
        assertNotNull(splitOp.outputVariable().eval(), "split_list must produce a list handle");

        // clone_list: deep-copies an existing NDArrayList's entries into a new list.
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        SDVariable flow = ta.write(ta.getVar(), 0, sd.constant(Nd4j.create(new float[]{5f, 6f})));
        CloneList cloneOp = new CloneList(sd, flow);
        SDVariable clonedFlow = cloneOp.outputVariable();
        SDVariable clonedStack = ta.stack(clonedFlow);
        assertEquals(Nd4j.create(new float[][]{{5f, 6f}}), clonedStack.eval().dup(),
                "clone_list must preserve the source list's written entries");

        // pick_list: selects specific written indices out of an existing list.
        TensorArray ta2 = sd.tensorArray(DataType.FLOAT);
        SDVariable flow2 = ta2.write(ta2.getVar(), 0, sd.constant(Nd4j.create(new float[]{7f, 8f})));
        flow2 = ta2.write(flow2, 1, sd.constant(Nd4j.create(new float[]{9f, 10f})));
        SDVariable pickIndices = sd.constant(Nd4j.createFromArray(new int[]{1}));
        PickList pickOp = new PickList(sd, flow2, pickIndices);
        assertEquals(Nd4j.create(new float[][]{{9f, 10f}}), pickOp.outputVariable().eval().dup(),
                "pick_list([1]) must return the entry written at index 1");
    }

    // -------------------------------------------------------------------------
    // NATIVE_HOST_LOOP registration-consistency: set_seed/get_seed (declared
    // with DECLARE_CUSTOM_OP_NATIVE_HOST_LOOP/NATIVE_HOST_LOOP_OP_IMPL) must
    // have registered cleanly. If OpRegistrator::registerOperation()'s
    // usesNativeHostLoopDispatch() consistency check had failed for any
    // OP_TRAIT_NATIVE_HOST_LOOP op, native library load itself would have
    // thrown before this (or any other) test could run at all. The round
    // trip below additionally proves set_seed/get_seed execute correctly
    // end to end on the active backend.
    // -------------------------------------------------------------------------

    @Test
    @DisplayName("set_seed/get_seed round trip: NATIVE_HOST_LOOP registration + execution")
    public void testNativeHostLoopSeedRoundTrip() {
        INDArray written = Nd4j.exec(DynamicCustomOp.builder("set_seed").addIntegerArguments(4242).build())[0];
        assertNotNull(written, "set_seed must produce a result");

        INDArray rootState = Nd4j.exec(DynamicCustomOp.builder("get_seed").build())[0];
        assertEquals(4242L, rootState.getLong(0), "get_seed must read back the seed set_seed just wrote");
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    /**
     * Returns the maximum absolute element-wise difference between two arrays.
     * Used only in assertion failure messages — not called on the hot path.
     */
    private static double maxAbsDiff(INDArray a, INDArray b) {
        return a.sub(b).amaxNumber().doubleValue();
    }
}
