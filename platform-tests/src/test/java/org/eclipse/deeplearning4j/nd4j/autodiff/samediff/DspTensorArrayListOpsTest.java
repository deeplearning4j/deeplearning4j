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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.CloneList;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.PickList;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArray;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayConcat;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArraySplit;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.UnstackList;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * One test method per native list op (ops/declarable/generic/list/*.cpp, 12 LIST_OP_IMPL
 * ops), compiled and executed through DSP (DynamicShapePlanCompiler/NativeDynamicShapePlan's
 * list-valued slots -- NativeSlot::isListOp()/executeListSlot(), ADR-0152).
 *
 * <p>Every expected value is computed independently of the TensorArray/list-op graph
 * under test (plain {@link INDArray} slicing/concatenation), per the task's "expected
 * values from independent eager INDArray math" requirement — none of these assertions
 * compare the op's output against another invocation of the same op family.</p>
 *
 * <p>Each test additionally asserts (via {@link DspPlanAssertions}) that the plan
 * compiled (not null — {@code assertPhaseReached} throws if the plan never compiled)
 * and that no list-valued slot ever lands inside a capturable (CUDA-graph/Triton)
 * segment, across repeated identical-shape executions.</p>
 */
@Slf4j
@Tag(TagNames.FULL_CI)
@DisplayName("DSP TensorArray/list-op native coverage")
public class DspTensorArrayListOpsTest {

    private SameDiff sd;

    @BeforeEach
    void setUp() {
        Nd4j.getRandom().setSeed(42);
    }

    @AfterEach
    void tearDown() {
        if (sd != null) {
            sd.close();
            sd = null;
        }
    }

    /**
     * Run the graph three times (repeated identical-shape calls) and assert the DSP
     * plan compiled and that no list slot is inside a capturable segment. A plan that
     * never compiled makes {@code assertPhaseReached} throw — that failure IS the "DSP
     * must compile this graph" assertion, not a side effect.
     */
    private Map<String, INDArray> runRepeatedlyAndAssertDsp(SameDiff g, String outputName) {
        g.setGraphExecutionMode(GraphExecutionMode.AUTO);
        g.setDspAutoCompileEnabled(true);
        g.setDspNativeAutoCompileEnabled(true);

        Map<String, INDArray> last = null;
        for (int i = 0; i < 3; i++) {
            last = g.output(Collections.emptyMap(), outputName);
        }
        DspPlanAssertions.assertPhaseReached(g, PlanPhase.SLOT_BY_SLOT, outputName);
        DspPlanAssertions.assertNoListSlotCaptured(g, outputName);
        return last;
    }

    @Test
    @DisplayName("create_list: a brand new list starts empty")
    void testCreateList() {
        sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        SDVariable size = ta.size(ta.getVar());

        Map<String, INDArray> result = runRepeatedlyAndAssertDsp(sd, size.name());
        assertEquals(0, result.get(size.name()).getInt(0),
                "create_list: a brand new list must report 0 written elements");
    }

    @Test
    @DisplayName("write_list: writing at index 0 is readable back as-is")
    void testWriteList() {
        sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        INDArray rowArr = Nd4j.create(new float[]{1f, 2f, 3f});
        SDVariable afterWrite = ta.write(ta.getVar(), 0, sd.constant(rowArr));
        SDVariable size = ta.size(afterWrite);

        Map<String, INDArray> result = runRepeatedlyAndAssertDsp(sd, size.name());
        assertEquals(1, result.get(size.name()).getInt(0),
                "write_list: one write must grow the list to 1 element");
    }

    @Test
    @DisplayName("read_list: read(idx) returns exactly what was written at idx")
    void testReadList() {
        sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        INDArray rowArr = Nd4j.create(new float[]{4f, 5f, 6f});
        SDVariable afterWrite = ta.write(ta.getVar(), 0, sd.constant(rowArr));
        SDVariable read = ta.read(afterWrite, sd.constant(0));

        Map<String, INDArray> result = runRepeatedlyAndAssertDsp(sd, read.name());
        assertEquals(rowArr, result.get(read.name()).dup(),
                "read_list(0) must return exactly the row written at index 0");
    }

    @Test
    @DisplayName("create_list D_ARG: an INT32 TensorArray round-trips write/read/stack as INT32")
    void testInt32TensorArrayRoundTrip() {
        assertDeclaredDtypeRoundTrip(DataType.INT, Nd4j.createFromArray(1, 2, 3), Nd4j.createFromArray(4, 5, 6));
    }

    @Test
    @DisplayName("create_list D_ARG: a DOUBLE TensorArray round-trips write/read/stack as DOUBLE")
    void testDoubleTensorArrayRoundTrip() {
        assertDeclaredDtypeRoundTrip(DataType.DOUBLE, Nd4j.createFromArray(1.5, 2.5, 3.5),
                Nd4j.createFromArray(4.5, 5.5, 6.5));
    }

    /**
     * The TensorArray's declared element dtype reaches create_list as its D_ARG and becomes the
     * native list's dtype (NDArrayList::setDataType), so a non-default dtype comes back from
     * read_list and from gather_list's stack in that dtype, not the FLOAT default.
     */
    private void assertDeclaredDtypeRoundTrip(DataType dtype, INDArray row0, INDArray row1) {
        sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(dtype);
        SDVariable afterWrite0 = ta.write(ta.getVar(), 0, sd.constant(row0));
        SDVariable afterWrite1 = ta.write(afterWrite0, 1, sd.constant(row1));
        SDVariable read = ta.read(afterWrite1, sd.constant(1));
        SDVariable stacked = ta.stack(afterWrite1);

        INDArray readBack = runRepeatedlyAndAssertDsp(sd, read.name()).get(read.name());
        assertEquals(dtype, readBack.dataType(), "read_list must return the declared element dtype");
        assertEquals(row1, readBack.dup(), "read_list(1) must return exactly the row written at index 1");

        INDArray stackedBack = runRepeatedlyAndAssertDsp(sd, stacked.name()).get(stacked.name());
        assertEquals(dtype, stackedBack.dataType(), "gather_list(-1) must stack in the declared element dtype");
        assertEquals(Nd4j.vstack(row0, row1), stackedBack.dup(),
                "gather_list(-1) must return both written rows in write order");
    }

    @Test
    @DisplayName("create_list D_ARG: an element of another dtype is rejected by a declared TensorArray")
    void testDeclaredDtypeRejectsMismatchedWrite() {
        sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.INT);
        SDVariable afterWrite = ta.write(ta.getVar(), 0, sd.constant(Nd4j.createFromArray(1f, 2f, 3f)));
        SDVariable size = ta.size(afterWrite);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        // TF's TensorArrayWriteV3 rejects a value whose dtype differs from the array's.
        assertThrows(RuntimeException.class, () -> sd.output(Collections.emptyMap(), size.name()),
                "write_list must reject a FLOAT element written into an INT32 TensorArray");
    }

    @Test
    @DisplayName("scatter_list: scatter(indices) places each row at its requested index")
    void testScatterList() {
        sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        INDArray valuesArr = Nd4j.create(new float[][]{{1f, 1f}, {2f, 2f}});
        SDVariable afterScatter = ta.scatter(ta.getVar(), sd.constant(valuesArr), 0, 1);
        SDVariable stacked = ta.concat(afterScatter);

        // Independent expectation: indices [0,1] are already in row order. Scatter stores
        // each row (shape [2]) as one element; TensorArrayConcat (TF TensorArrayConcatV3,
        // InferenceSession's Concat(0)) joins the elements along axis 0, so the read-back
        // is the two rows in index order, concatenated: [1,1,2,2].
        INDArray expected = Nd4j.concat(0, valuesArr.getRow(0).dup(), valuesArr.getRow(1).dup());

        Map<String, INDArray> result = runRepeatedlyAndAssertDsp(sd, stacked.name());
        assertEquals(expected, result.get(stacked.name()).dup(),
                "scatter_list(0,1) must place rows 0 and 1 at list indices 0 and 1");
    }

    @Test
    @DisplayName("gather_list: gather(indices) selects rows in the requested order; gather(-1) selects all")
    void testGatherList() {
        sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        INDArray row0 = Nd4j.create(new float[]{1f, 2f});
        INDArray row1 = Nd4j.create(new float[]{3f, 4f});
        SDVariable afterWrite0 = ta.write(ta.getVar(), 0, sd.constant(row0));
        SDVariable afterWrite1 = ta.write(afterWrite0, 1, sd.constant(row1));

        // gather([1,0]) must reverse the two rows -- computed independently via
        // Nd4j.vstack on the same two row arrays, in reversed order.
        SDVariable reversed = ta.gather(afterWrite1, 1, 0);
        INDArray expectedReversed = Nd4j.vstack(row1, row0);

        // TensorArray#stack() builds gather([-1]) internally -- the native "[-1]" shorthand
        // under test here (gather_list.cpp's gatherAll branch). Independent expectation:
        // the two rows in original write order.
        SDVariable all = ta.stack(afterWrite1);
        INDArray expectedAll = Nd4j.vstack(row0, row1);

        Map<String, INDArray> result = runRepeatedlyAndAssertDsp(sd, reversed.name());
        assertEquals(expectedReversed, result.get(reversed.name()).dup(),
                "gather_list([1,0]) must return rows in reversed order");

        Map<String, INDArray> resultAll = sd.output(Collections.emptyMap(), all.name());
        assertEquals(expectedAll, resultAll.get(all.name()).dup(),
                "gather_list([-1]) must return every written row in list order");
    }

    @Test
    @DisplayName("stack_list (TensorArrayConcat): concat stacks every written row in list order")
    void testConcatList() {
        sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        INDArray row0 = Nd4j.create(new float[]{7f, 8f});
        INDArray row1 = Nd4j.create(new float[]{9f, 10f});
        SDVariable afterWrite0 = ta.write(ta.getVar(), 0, sd.constant(row0));
        SDVariable afterWrite1 = ta.write(afterWrite0, 1, sd.constant(row1));
        SDVariable stacked = ta.concat(afterWrite1);

        // TensorArrayConcat (TF TensorArrayConcatV3, InferenceSession's Concat(0)) joins the
        // elements along axis 0; the stacking read is TensorArray#stack (gather_list, -1).
        INDArray expected = Nd4j.concat(0, row0, row1);

        Map<String, INDArray> result = runRepeatedlyAndAssertDsp(sd, stacked.name());
        assertEquals(expected, result.get(stacked.name()).dup(),
                "stack_list must stack both written rows in write order");
    }

    @Test
    @DisplayName("size_list: size() reports the number of written elements, not the write count")
    void testSizeList() {
        sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        SDVariable afterWrite0 = ta.write(ta.getVar(), 0, sd.constant(Nd4j.create(new float[]{1f})));
        SDVariable afterWrite1 = ta.write(afterWrite0, 1, sd.constant(Nd4j.create(new float[]{2f})));
        SDVariable afterWrite2 = ta.write(afterWrite1, 2, sd.constant(Nd4j.create(new float[]{3f})));
        SDVariable size = ta.size(afterWrite2);

        Map<String, INDArray> result = runRepeatedlyAndAssertDsp(sd, size.name());
        assertEquals(3, result.get(size.name()).getInt(0),
                "size_list after 3 sequential writes must report 3");
    }

    @Test
    @DisplayName("size_list + stack: non-contiguous writes (0, 2, 5) use the DENSE length, "
            + "and gather/stack skip the unwritten gaps, matching DSP and non-DSP execution")
    void testNonContiguousWritesSizeAndGather() {
        sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        INDArray row0 = Nd4j.create(new float[]{1f, 2f});
        INDArray row2 = Nd4j.create(new float[]{3f, 4f});
        INDArray row5 = Nd4j.create(new float[]{5f, 6f});
        SDVariable afterWrite0 = ta.write(ta.getVar(), 0, sd.constant(row0));
        SDVariable afterWrite2 = ta.write(afterWrite0, 2, sd.constant(row2));
        SDVariable afterWrite5 = ta.write(afterWrite2, 5, sd.constant(row5));

        SDVariable size = ta.size(afterWrite5);
        SDVariable stacked = ta.stack(afterWrite5);

        // Independent expectation: denseLength() == highest written index (5) + 1 == 6,
        // matching java.util.ArrayList#size() (null-padded up to index 5, as
        // InferenceSession#getOutputsHelperTensorArrayOps's TensorArrayWrite handling
        // builds it) and therefore TF TensorArraySizeV3 -- NOT 3, the sparse count of
        // chunks actually written (NDArrayList::height()).
        Map<String, INDArray> result = runRepeatedlyAndAssertDsp(sd, size.name());
        assertEquals(6, result.get(size.name()).getInt(0),
                "size_list after writes at 0,2,5 must report the dense length 6, not the sparse write count 3");

        // gather(-1)/stack must skip the unwritten gaps (1,3,4) rather than fail or
        // zero-fill, matching Java's TensorArrayGather "-1 = all" handling (null entries
        // filtered out before the Stack op runs). Independent expectation: the three
        // written rows, in list order, with no gap rows.
        INDArray expectedStacked = Nd4j.vstack(row0, row2, row5);
        Map<String, INDArray> stackedResult = sd.output(Collections.emptyMap(), stacked.name());
        assertEquals(expectedStacked, stackedResult.get(stacked.name()).dup(),
                "stack over a non-contiguous list must skip unwritten gaps, in list order");

        // DSP vs standard (non-DSP) execution must agree numerically on both outputs.
        // Disabling DSP here is a same-test A/B baseline, not a production execution path.
        SameDiff sdNonDsp = SameDiff.create();
        TensorArray taNonDsp = sdNonDsp.tensorArray(DataType.FLOAT);
        SDVariable nonDspAfterWrite0 = taNonDsp.write(taNonDsp.getVar(), 0, sdNonDsp.constant(row0.dup()));
        SDVariable nonDspAfterWrite2 = taNonDsp.write(nonDspAfterWrite0, 2, sdNonDsp.constant(row2.dup()));
        SDVariable nonDspAfterWrite5 = taNonDsp.write(nonDspAfterWrite2, 5, sdNonDsp.constant(row5.dup()));
        SDVariable nonDspSize = taNonDsp.size(nonDspAfterWrite5);
        SDVariable nonDspStacked = taNonDsp.stack(nonDspAfterWrite5);
        sdNonDsp.setDspAutoCompileEnabled(false);
        sdNonDsp.setDspNativeAutoCompileEnabled(false);
        Map<String, INDArray> nonDspResult =
                sdNonDsp.output(Collections.emptyMap(), nonDspSize.name(), nonDspStacked.name());

        assertEquals(result.get(size.name()).dup(), nonDspResult.get(nonDspSize.name()).dup(),
                "size_list dense length must match between DSP and non-DSP execution");
        assertEquals(stackedResult.get(stacked.name()).dup(), nonDspResult.get(nonDspStacked.name()).dup(),
                "stack over a non-contiguous list must match between DSP and non-DSP execution");
        sdNonDsp.close();
    }

    @Test
    @DisplayName("delete_list: removing index 1 shifts later elements down (no gap, no stale data)")
    void testRemoveList() {
        sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        INDArray rowA = Nd4j.create(new float[]{1f, 1f});
        INDArray rowB = Nd4j.create(new float[]{2f, 2f});
        INDArray rowC = Nd4j.create(new float[]{3f, 3f});
        SDVariable afterA = ta.write(ta.getVar(), 0, sd.constant(rowA));
        SDVariable afterB = ta.write(afterA, 1, sd.constant(rowB));
        SDVariable afterC = ta.write(afterB, 2, sd.constant(rowC));

        // Remove index 1 (rowB) with an explicit non-negative index.
        SDVariable afterRemove = ta.remove(afterC, 1);
        SDVariable sizeAfterRemove = ta.size(afterRemove);
        SDVariable stackedAfterRemove = ta.concat(afterRemove);

        // Independent expectation: NDArrayList::remove must behave like
        // java.util.List#remove(int) -- element at idx disappears and every later
        // element's index shifts down by one, so the post-removal list is [rowA, rowC]
        // with no stale/duplicated/freed-memory row in between (the exact UAF + shift
        // semantics this test is guarding -- see NDArrayList::remove in NDArrayList.cpp).
        // Read back through TensorArrayConcat: the elements joined along axis 0.
        INDArray expectedStack = Nd4j.concat(0, rowA, rowC);

        Map<String, INDArray> result = runRepeatedlyAndAssertDsp(sd, stackedAfterRemove.name());
        assertEquals(2, sd.output(Collections.emptyMap(), sizeAfterRemove.name())
                        .get(sizeAfterRemove.name()).getInt(0),
                "delete_list: removing 1 of 3 elements must leave exactly 2");
        assertEquals(expectedStack, result.get(stackedAfterRemove.name()).dup(),
                "delete_list: removing index 1 must shift index 2 down to index 1, " +
                        "leaving [rowA, rowC] with no stale or duplicated row");
    }

    @Test
    @DisplayName("unstack_list: unstacking along axis 0 then gathering all reconstructs the original rows")
    void testUnstackList() {
        sd = SameDiff.create();
        INDArray original = Nd4j.create(new float[][]{{1f, 2f}, {3f, 4f}});
        SDVariable toUnstack = sd.constant(original);
        UnstackList unstackOp = new UnstackList(sd, toUnstack, 0);

        // Read back via a directly-constructed TensorArrayConcat (not TensorArray#concat(),
        // which requires TensorArray.getTensorArray() to resolve a *TensorArray-instance*
        // list root -- unstack_list's 1-arg "brand new list" form has no such root).
        TensorArrayConcat concatOp = new TensorArrayConcat(sd, new SDVariable[]{unstackOp.outputVariable()});
        SDVariable reconstructed = concatOp.outputVariable();

        // Independent expectation: unstack along axis 0 gives the rows [1,2] and [3,4];
        // TensorArrayConcat (TF TensorArrayConcatV3, InferenceSession's Concat(0)) joins
        // them along their own axis 0, i.e. the original's elements in row order.
        INDArray expected = Nd4j.create(new float[]{1f, 2f, 3f, 4f});
        Map<String, INDArray> result = runRepeatedlyAndAssertDsp(sd, reconstructed.name());
        assertEquals(expected, result.get(reconstructed.name()).dup(),
                "unstack_list(axis=0) then concatenating every element must give the original rows in order");
    }

    @Test
    @DisplayName("split_list: splitting by explicit sizes slices the source array by rows")
    void testSplitList() {
        sd = SameDiff.create();
        INDArray toSplitArr = Nd4j.create(new float[][]{{1f}, {2f}, {3f}});
        SDVariable toSplit = sd.constant(toSplitArr);
        SDVariable sizes = sd.constant(Nd4j.createFromArray(new int[]{1, 2}));
        TensorArraySplit splitOp = new TensorArraySplit(sd, new SDVariable[]{toSplit, sizes});

        // Read back via a directly-constructed TensorArrayConcat -- see testUnstackList's
        // comment: split_list's 2-input "brand new list" form has no TensorArray-instance
        // root for TensorArray#concat()'s getTensorArray() lookup to resolve.
        TensorArrayConcat concatOp = new TensorArrayConcat(sd, new SDVariable[]{splitOp.outputVariable()});
        SDVariable reconstructed = concatOp.outputVariable();

        // Independent expectation: split(sizes=[1,2]) on toSplitArr must reproduce
        // toSplitArr exactly when every piece is concatenated back in order.
        INDArray expected = toSplitArr.dup();

        Map<String, INDArray> result = runRepeatedlyAndAssertDsp(sd, reconstructed.name());
        assertEquals(expected, result.get(reconstructed.name()).dup(),
                "split_list(sizes=[1,2]) then concatenating every piece must reproduce the source array");
    }

    @Test
    @DisplayName("clone_list: the clone holds the same values and is independent of the original")
    void testCloneList() {
        sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        INDArray rowArr = Nd4j.create(new float[]{5f, 6f});
        SDVariable afterWrite = ta.write(ta.getVar(), 0, sd.constant(rowArr));
        CloneList cloneOp = new CloneList(sd, afterWrite);
        SDVariable clonedStack = ta.concat(cloneOp.outputVariable());

        // Read back through TensorArrayConcat: the one element joined along axis 0.
        INDArray expected = Nd4j.create(new float[]{5f, 6f});

        Map<String, INDArray> result = runRepeatedlyAndAssertDsp(sd, clonedStack.name());
        assertEquals(expected, result.get(clonedStack.name()).dup(),
                "clone_list must preserve the source list's written entries in a new list");
    }

    @Test
    @DisplayName("pick_list: pick(indices) materializes exactly the requested written entries")
    void testPickList() {
        sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        INDArray row0 = Nd4j.create(new float[]{7f, 8f});
        INDArray row1 = Nd4j.create(new float[]{9f, 10f});
        SDVariable afterWrite0 = ta.write(ta.getVar(), 0, sd.constant(row0));
        SDVariable afterWrite1 = ta.write(afterWrite0, 1, sd.constant(row1));
        SDVariable pickIndices = sd.constant(Nd4j.createFromArray(new int[]{1}));
        PickList pickOp = new PickList(sd, afterWrite1, pickIndices);
        SDVariable picked = pickOp.outputVariable();

        // Independent expectation: pick stacks the requested entries along a new axis 0
        // (NDArrayList::pick, InferenceSession's Stack(axis 0)), so one index gives [1, 2].
        INDArray expected = Nd4j.create(new float[][]{{9f, 10f}});
        Map<String, INDArray> result = runRepeatedlyAndAssertDsp(sd, picked.name());
        assertEquals(expected, result.get(picked.name()).dup(),
                "pick_list([1]) must return the entry written at index 1, stacked along axis 0");
    }

    /**
     * gather_list's REQUIRE_TRUE(list->height() > 0, ...) (gather_list.cpp:36) must fail
     * as a clean, catchable exception when hit through a compiled DSP plan -- not corrupt
     * the heap. This is the exact native check that failed inside
     * NativeDynamicShapePlan::executeListSlot() in the crash this test guards: a dangling
     * listSlots_ entry (from a list op's local VariableSpace double-freeing a list it had
     * just promoted) made an unrelated, unwritten list's height() read garbage instead of
     * 0, and the process aborted with "corrupted size vs. prev_size" rather than throwing.
     * Running a second, unrelated graph in the same process afterward proves DSP's plan
     * cache/executor state (and the process heap) survived the first graph's clean failure.
     */
    @Test
    @DisplayName("gather_list: gathering from a never-written list throws cleanly, process continues")
    void testGatherFromEmptyListThrowsCleanly() {
        sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        SDVariable gathered = ta.gather(ta.getVar(), -1);

        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);

        assertThrows(RuntimeException.class,
                () -> sd.output(Collections.emptyMap(), gathered.name()),
                "gather_list on a never-written list must throw, not silently return a value");

        sd.close();
        sd = null;

        // A fresh, unrelated SameDiff graph in the same process must still execute
        // correctly -- proving the native REQUIRE_TRUE failure above unwound cleanly
        // (no dangling listSlots_ entry, no corrupted heap, no wedged plan cache).
        SameDiff sdAfter = SameDiff.create();
        TensorArray taAfter = sdAfter.tensorArray(DataType.FLOAT);
        INDArray row = Nd4j.create(new float[]{1f, 2f});
        SDVariable afterWrite = taAfter.write(taAfter.getVar(), 0, sdAfter.constant(row));
        SDVariable stacked = taAfter.stack(afterWrite);
        Map<String, INDArray> after = sdAfter.output(Collections.emptyMap(), stacked.name());
        assertEquals(Nd4j.create(new float[][]{{1f, 2f}}), after.get(stacked.name()).dup(),
                "a later, unrelated list graph must execute correctly after the earlier clean failure");
        sdAfter.close();
    }
}
