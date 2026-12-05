package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;


import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.TestInfo;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.CloneList;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.PickList;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArray;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayConcat;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayGather;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayRead;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayRemove;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayScatter;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArraySplit;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayWrite;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.UnstackList;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import javax.annotation.concurrent.NotThreadSafe;
import java.util.Map;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
@NotThreadSafe
public class TestTensorOpsValidation extends BaseOpValidation {


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSize(Nd4jBackend backend, TestInfo testInfo) {
        SameDiff sameDiff = SameDiff.create();
        TensorArray tensorArray = sameDiff.tensorArray(DataType.DOUBLE);
        SDVariable one = sameDiff.var("x", Nd4j.ones(1));
        SDVariable two = sameDiff.var(one);
        SDVariable write = tensorArray.write(one, 0, two);
        write.addControlDependency(two);
        SDVariable three = tensorArray.write(one,1,two);
        three.addControlDependency(write);
        SDVariable size =tensorArray.size(tensorArray.getVar());
        size.addControlDependency(three);
        Map<String, INDArray> output = sameDiff.output((Map<String, INDArray>) null, size.name());
        assertEquals(Nd4j.createFromArray(2).reshape(output.get(size.name()).shape()),output.get(size.name()));

    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTensorInsertRemove(Nd4jBackend backend, TestInfo testInfo) {
        SameDiff sameDiff = SameDiff.create();
        TensorArray tensorArray = sameDiff.tensorArray(DataType.DOUBLE);
        SDVariable one = sameDiff.var("x", Nd4j.ones(1));
        SDVariable two = sameDiff.var(one);
        SDVariable write = tensorArray.write(one, 0, two);
        write.addControlDependency(two);
        SDVariable read = tensorArray.read(0);
        read.addControlDependency(write);
        Map<String, INDArray> output = sameDiff.output((Map<String, INDArray>) null, read.name());
        assertEquals(Nd4j.ones(DataType.DOUBLE,1).reshape(1),output.get(read.name()).reshape(1));
        SDVariable remove = tensorArray.remove(tensorArray.getVar(), 0);
        remove.addControlDependency(read);
        // List ops are value-semantic (TF TensorListPopBack/Erase: an op returns a NEW
        // list value: it does not mutate the list visible through any OTHER existing
        // handle -- see ADR-0152 and every write->read/write->stack chain elsewhere in
        // this codebase, which all thread the latest returned handle forward the same
        // way). tensorArray.outputVariable() is the ORIGINAL create_list handle, from
        // before either the write or the remove above; reading size through it is not
        // "read the list after removal," it is "read whatever the pre-mutation handle's
        // value is under this contract" -- size() must be read from remove's own output,
        // the handle that actually represents the post-removal list.
        SDVariable read2  = tensorArray.size(remove);
        read2.addControlDependency(remove);
        output = sameDiff.output((Map<String, INDArray>) null, read2.name());
        assertEquals(Nd4j.zeros(DataType.INT32,1).reshape(1),output.get(read2.name()).reshape(1));
    }

    /**
     * Gradient check for the write &lt;-&gt; read pairing (BaseTensorOp#doDiff, see
     * TensorArrayWrite#doDiff / TensorArrayRead#doDiff): a value written into a list at
     * an index must receive back, as its gradient, exactly whatever gradient was produced
     * for the value later read from that same index.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testWriteReadGradient(Nd4jBackend backend, TestInfo testInfo) {
        SameDiff sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.DOUBLE);
        SDVariable listHandle = ta.getVar();
        SDVariable value = sd.var("value", Nd4j.rand(DataType.DOUBLE, 3));
        SDVariable idx = sd.constant(Nd4j.createFromArray(0));
        SDVariable written = new TensorArrayWrite(sd, new SDVariable[]{listHandle, idx, value, listHandle}).outputVariable();
        SDVariable read = new TensorArrayRead(sd, new SDVariable[]{written, idx}).outputVariable();
        sd.mean("loss", read).markAsLoss();
        assertTrue("Grad check failed for TensorArrayWrite <-> TensorArrayRead", GradCheckUtil.checkGradients(sd, null));
    }

    /**
     * Gradient check for the scatter &lt;-&gt; gather pairing (TensorArrayScatter#doDiff /
     * TensorArrayGather#doDiff): values scattered into a list at a set of indices must
     * receive back, as their gradient, exactly whatever gradient was produced for the
     * values later gathered from those same indices.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testScatterGatherGradient(Nd4jBackend backend, TestInfo testInfo) {
        SameDiff sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.DOUBLE);
        SDVariable listHandle = ta.getVar();
        SDVariable values = sd.var("values", Nd4j.rand(DataType.DOUBLE, 3, 2, 2));
        SDVariable indices = sd.constant(Nd4j.createFromArray(0, 1, 2));
        SDVariable scattered = new TensorArrayScatter(sd, new SDVariable[]{listHandle, indices, values, listHandle}).outputVariable();
        SDVariable gathered = new TensorArrayGather(sd, new SDVariable[]{scattered, indices}).outputVariable();
        sd.mean("loss", gathered).markAsLoss();
        assertTrue("Grad check failed for TensorArrayScatter <-> TensorArrayGather", GradCheckUtil.checkGradients(sd, null));
    }

    /**
     * Gradient check for the split &lt;-&gt; concat pairing (TensorArraySplit#doDiff /
     * TensorArrayConcat#doDiff): this also exercises TensorArraySplit's list auto-sizing
     * execution path (see InferenceSession#getOutputsHelperTensorArrayOps), since
     * TensorArrayConcat#doDiff passes the forward list itself - rather than a literal
     * sizes vector - as the reconstructed split's sizes argument.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSplitConcatGradient(Nd4jBackend backend, TestInfo testInfo) {
        SameDiff sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.DOUBLE);
        SDVariable listHandle = ta.getVar();
        SDVariable values = sd.var("values", Nd4j.rand(DataType.DOUBLE, 7, 3));
        SDVariable sizes = sd.constant(Nd4j.createFromArray(3, 4));
        SDVariable split = new TensorArraySplit(sd, new SDVariable[]{listHandle, values, sizes}).outputVariable();
        SDVariable concatenated = new TensorArrayConcat(sd, split).outputVariable();
        sd.mean("loss", concatenated).markAsLoss();
        assertTrue("Grad check failed for TensorArraySplit <-> TensorArrayConcat", GradCheckUtil.checkGradients(sd, null));
    }

    /**
     * Gradient check for the unstack &lt;-&gt; stack pairing (UnstackList#doDiff): this also
     * exercises TensorArrayGather's "[-1, axis]" execution-time extension (see
     * InferenceSession#getOutputsHelperTensorArrayOps), since UnstackList#doDiff stacks
     * the gradient list back together along the same axis the forward unstack used.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testUnstackStackGradient(Nd4jBackend backend, TestInfo testInfo) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", Nd4j.rand(DataType.DOUBLE, 4, 3));
        SDVariable unstacked = new UnstackList(sd, input, 0).outputVariable();
        SDVariable allIndex = sd.constant(Nd4j.createFromArray(-1));
        SDVariable stacked = new TensorArrayGather(sd, new SDVariable[]{unstacked, allIndex}).outputVariable();
        sd.mean("loss", stacked).markAsLoss();
        assertTrue("Grad check failed for UnstackList <-> TensorArrayGather(stack)", GradCheckUtil.checkGradients(sd, null));
    }

    /**
     * Gradient check for CloneList#doDiff: clone is the identity on list contents, so a
     * value written, cloned, then read back out of the clone must receive back, as its
     * gradient, exactly whatever gradient was produced for that read - proving
     * BaseTensorOp#resolveListRoot correctly treats CloneList as a transparent
     * passthrough rather than a list root.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCloneGradient(Nd4jBackend backend, TestInfo testInfo) {
        SameDiff sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.DOUBLE);
        SDVariable listHandle = ta.getVar();
        SDVariable value = sd.var("value", Nd4j.rand(DataType.DOUBLE, 3));
        SDVariable idx = sd.constant(Nd4j.createFromArray(0));
        SDVariable written = new TensorArrayWrite(sd, new SDVariable[]{listHandle, idx, value, listHandle}).outputVariable();
        SDVariable cloned = new CloneList(sd, written).outputVariable();
        SDVariable read = new TensorArrayRead(sd, new SDVariable[]{cloned, idx}).outputVariable();
        sd.mean("loss", read).markAsLoss();
        assertTrue("Grad check failed for CloneList identity passthrough", GradCheckUtil.checkGradients(sd, null));
    }

    /**
     * Gradient check for PickList#doDiff: picking a set of already-written indices back
     * out of a list is the same algebra as gather_list's specific-indices case (see
     * PickList#doDiff), scattering the incoming gradient back into the shared gradient
     * list at those same indices.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPickGradient(Nd4jBackend backend, TestInfo testInfo) {
        SameDiff sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.DOUBLE);
        SDVariable listHandle = ta.getVar();
        SDVariable values = sd.var("values", Nd4j.rand(DataType.DOUBLE, 3, 2));
        SDVariable indices = sd.constant(Nd4j.createFromArray(0, 1, 2));
        SDVariable scattered = new TensorArrayScatter(sd, new SDVariable[]{listHandle, indices, values, listHandle}).outputVariable();
        SDVariable picked = new PickList(sd, scattered, indices).outputVariable();
        sd.mean("loss", picked).markAsLoss();
        assertTrue("Grad check failed for PickList", GradCheckUtil.checkGradients(sd, null));
    }

    /**
     * Gradient check for TensorArrayRemove#doDiff: removing an interior element shifts
     * every later position down by one (forward element j of the post-removal list is
     * pre-removal element j for j &lt; idx, and pre-removal element j+1 for j &gt;= idx),
     * so the gradient must invert that shift exactly: later positions' gradients move UP
     * by one to land back at their original (pre-removal) position, and the removed
     * position itself gets an explicit zero (nothing downstream ever depended on it).
     * Builds a list of 4 distinct elements, removes interior index 1, and weights each of
     * the 3 remaining elements differently (10x/20x/30x) so every remapped position is
     * individually distinguishable - then checks both the generic finite-difference grad
     * check AND the exact analytic value of "values"'s gradient against the expected
     * zero-at-removed/shifted-weight-elsewhere pattern.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRemoveGradient(Nd4jBackend backend, TestInfo testInfo) {
        SameDiff sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.DOUBLE);
        SDVariable listHandle = ta.getVar();
        SDVariable values = sd.var("values", Nd4j.create(new double[][]{{1, 1}, {2, 2}, {3, 3}, {4, 4}}));
        SDVariable scatterIndices = sd.constant(Nd4j.createFromArray(0, 1, 2, 3));
        SDVariable scattered = new TensorArrayScatter(sd, new SDVariable[]{listHandle, scatterIndices, values, listHandle}).outputVariable();
        int removeIdx = 1;
        SDVariable removed = new TensorArrayRemove(sd, scattered, removeIdx).outputVariable();
        SDVariable remainingIndices = sd.constant(Nd4j.createFromArray(0, 1, 2));
        SDVariable remaining = new TensorArrayGather(sd, new SDVariable[]{removed, remainingIndices}).outputVariable();
        SDVariable weights = sd.constant(Nd4j.create(new double[][]{{10, 10}, {20, 20}, {30, 30}}));
        SDVariable weighted = remaining.mul(weights);
        sd.mean("loss", weighted).markAsLoss();

        INDArray valuesGrad = sd.calculateGradients(null, "values").get("values");
        INDArray expected = Nd4j.create(new double[][]{
                {10.0 / 6, 10.0 / 6},
                {0.0, 0.0},
                {20.0 / 6, 20.0 / 6},
                {30.0 / 6, 30.0 / 6}});
        assertEquals(expected, valuesGrad);

        assertTrue("Grad check failed for TensorArrayRemove index-shift gradient", GradCheckUtil.checkGradients(sd, null));
    }

    /**
     * TensorArrayRemove#doDiff when the removed element was the list's only element: the
     * accumulated post-removal gradient list is empty (size 0), so the removed position's
     * zero contribution comes from BaseTensorOp#zeroElementTemplate - the forward write's
     * own value argument - rather than from the (empty) gradient list itself. The gather
     * below reads zero elements from the post-removal list (an
     * explicit empty int-vector index, not "-1"), so the loss carries no list content at
     * all; its only purpose is to give TensorArrayRemove's output a real gradient
     * consumer. sum (not mean) of that empty tensor is a well-defined 0, so "value"'s
     * final gradient is exactly a zero tensor of its own shape, with no NaN.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRemoveGradientSingleElement(Nd4jBackend backend, TestInfo testInfo) {
        SameDiff sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.DOUBLE);
        SDVariable listHandle = ta.getVar();
        SDVariable value = sd.var("value", Nd4j.create(new double[]{7, 9}));
        SDVariable idx = sd.constant(Nd4j.createFromArray(0));
        SDVariable written = new TensorArrayWrite(sd, new SDVariable[]{listHandle, idx, value, listHandle}).outputVariable();
        SDVariable removed = new TensorArrayRemove(sd, written, 0).outputVariable();
        //Nd4j.empty(DataType.INT) is rank-0 (see Nd4j#emptyWithShape's "rank-0 empty is the
        //per-type empty array" comment) - TensorArrayGather's execution-time check requires
        //a rank-1 vector even when it carries zero elements, so build the empty index set
        //with an explicit [0] shape instead.
        SDVariable emptyIndices = sd.constant(Nd4j.emptyWithShape(new long[]{0}, DataType.INT));
        SDVariable emptyRead = new TensorArrayGather(sd, new SDVariable[]{removed, emptyIndices}).outputVariable();
        sd.sum("loss", emptyRead).markAsLoss();

        INDArray valueGrad = sd.calculateGradients(null, "value").get("value");
        assertEquals(Nd4j.zeros(DataType.DOUBLE, 2), valueGrad);
    }

    /**
     * TensorArrayRemove#doDiff removing the LAST index of a 3-element list: every
     * remaining position is already &lt; idx, so {@code shiftedIdx} equals the identity
     * mapping and nothing actually moves - only the removed (last) position gets the
     * explicit zero row. Distinguishes "no shift needed" from the interior-index case in
     * {@link #testRemoveGradient}, where positions genuinely move.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRemoveGradientLastIndex(Nd4jBackend backend, TestInfo testInfo) {
        SameDiff sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.DOUBLE);
        SDVariable listHandle = ta.getVar();
        SDVariable values = sd.var("values", Nd4j.create(new double[][]{{1, 1}, {2, 2}, {3, 3}}));
        SDVariable scatterIndices = sd.constant(Nd4j.createFromArray(0, 1, 2));
        SDVariable scattered = new TensorArrayScatter(sd, new SDVariable[]{listHandle, scatterIndices, values, listHandle}).outputVariable();
        int removeIdx = 2;
        SDVariable removed = new TensorArrayRemove(sd, scattered, removeIdx).outputVariable();
        SDVariable remainingIndices = sd.constant(Nd4j.createFromArray(0, 1));
        SDVariable remaining = new TensorArrayGather(sd, new SDVariable[]{removed, remainingIndices}).outputVariable();
        SDVariable weights = sd.constant(Nd4j.create(new double[][]{{10, 10}, {20, 20}}));
        SDVariable weighted = remaining.mul(weights);
        sd.mean("loss", weighted).markAsLoss();

        INDArray valuesGrad = sd.calculateGradients(null, "values").get("values");
        INDArray expected = Nd4j.create(new double[][]{
                {10.0 / 4, 10.0 / 4},
                {20.0 / 4, 20.0 / 4},
                {0.0, 0.0}});
        assertEquals(expected, valuesGrad);

        assertTrue("Grad check failed for TensorArrayRemove last-index gradient", GradCheckUtil.checkGradients(sd, null));
    }

    /**
     * TensorArrayRemove#doDiff on a list produced by TensorArraySplit: unlike write/scatter/
     * unstack-produced lists, where every element has the same shape, split's chunks have a
     * dim-0 extent equal to their OWN entry in the sizes vector - element 0 here is [2, 2]
     * (sizes[0] = 2) and element 1 is [3, 2] (sizes[1] = 3). The removed position's zero
     * contribution (BaseTensorOp#zeroElementTemplate's TensorArraySplit branch) must use
     * THAT position's own size, not a shape shared uniformly across positions - exercising
     * exactly the bug fixed in zeroElementTemplate (previously zerosLike(value).mean(false, 0),
     * which always returned [2]-shaped zeros derived from "values"'s trailing dims only,
     * regardless of which chunk was being asked for). Removes index 0, so the "values"
     * gradient must be an exact zero [2, 2] block at rows 0-1 (the removed chunk) and the
     * remaining chunk's weighted mean-gradient at rows 2-4.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRemoveGradientAfterSplit(Nd4jBackend backend, TestInfo testInfo) {
        SameDiff sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.DOUBLE);
        SDVariable listHandle = ta.getVar();
        SDVariable values = sd.var("values", Nd4j.create(new double[][]{
                {1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}}));
        SDVariable sizes = sd.constant(Nd4j.createFromArray(2, 3));
        SDVariable split = new TensorArraySplit(sd, new SDVariable[]{listHandle, values, sizes}).outputVariable();
        int removeIdx = 0;
        SDVariable removed = new TensorArrayRemove(sd, split, removeIdx).outputVariable();
        SDVariable remainingIdx = sd.constant(Nd4j.createFromArray(0));
        SDVariable remaining = new TensorArrayRead(sd, new SDVariable[]{removed, remainingIdx}).outputVariable();
        SDVariable weights = sd.constant(Nd4j.create(new double[][]{{10, 10}, {20, 20}, {30, 30}}));
        SDVariable weighted = remaining.mul(weights);
        sd.mean("loss", weighted).markAsLoss();

        INDArray valuesGrad = sd.calculateGradients(null, "values").get("values");
        INDArray expected = Nd4j.create(new double[][]{
                {0.0, 0.0},
                {0.0, 0.0},
                {10.0 / 6, 10.0 / 6},
                {20.0 / 6, 20.0 / 6},
                {30.0 / 6, 30.0 / 6}});
        assertEquals(expected, valuesGrad);

        assertTrue("Grad check failed for TensorArrayRemove after TensorArraySplit", GradCheckUtil.checkGradients(sd, null));
    }

    /**
     * Shape-calculation check (BaseTensorOp#calculateOutputShape falls back to
     * DynamicCustomOp's real implementation now that the throwing override has been
     * removed) for every array-returning op in this family: read, gather, and concat all
     * resolve their output shape structurally from the list's actual runtime elements,
     * not from a declared static shape.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testArrayReturningOpsShapes(Nd4jBackend backend, TestInfo testInfo) {
        SameDiff sd = SameDiff.create();
        TensorArray ta = sd.tensorArray(DataType.DOUBLE);
        SDVariable listHandle = ta.getVar();
        SDVariable values = sd.var("values", Nd4j.rand(DataType.DOUBLE, 3, 2, 2));
        SDVariable indices = sd.constant(Nd4j.createFromArray(0, 1, 2));
        SDVariable scattered = new TensorArrayScatter(sd, new SDVariable[]{listHandle, indices, values, listHandle}).outputVariable();
        SDVariable read0 = new TensorArrayRead(sd, new SDVariable[]{scattered, sd.constant(Nd4j.createFromArray(0))}).outputVariable();
        SDVariable gathered = new TensorArrayGather(sd, new SDVariable[]{scattered, indices}).outputVariable();
        SDVariable concatenated = new TensorArrayConcat(sd, scattered).outputVariable();
        Map<String, INDArray> output = sd.output((Map<String, INDArray>) null, read0.name(), gathered.name(), concatenated.name());
        assertArrayEquals(new long[]{2, 2}, output.get(read0.name()).shape());
        assertArrayEquals(new long[]{3, 2, 2}, output.get(gathered.name()).shape());
        assertArrayEquals(new long[]{6, 2}, output.get(concatenated.name()).shape());
    }

    /**
     * Execution smoke test for the three newly-wired list ops (UnstackList, CloneList,
     * PickList - see InferenceSession#getOutputsHelperTensorArrayOps), confirming they
     * run to completion and produce correct values on whatever backend this test matrix
     * covers: unstack a tensor into a list, clone that list, pick two elements back out
     * of the clone, and separately gather every element of the original (unstacked) list
     * back into a single tensor to confirm unstack's inverse reconstructs the input.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testUnstackCloneAndPickExecute(Nd4jBackend backend, TestInfo testInfo) {
        SameDiff sd = SameDiff.create();
        INDArray inputArr = Nd4j.linspace(1, 12, 12, DataType.DOUBLE).reshape(4, 3);
        SDVariable input = sd.var("input", inputArr);
        SDVariable unstacked = new UnstackList(sd, input, 0).outputVariable();
        SDVariable cloned = new CloneList(sd, unstacked).outputVariable();
        SDVariable picked = new PickList(sd, cloned, 0, 2).outputVariable();
        SDVariable stackedBack = new TensorArrayGather(sd, new SDVariable[]{unstacked, sd.constant(Nd4j.createFromArray(-1))}).outputVariable();
        Map<String, INDArray> output = sd.output((Map<String, INDArray>) null, picked.name(), stackedBack.name());
        assertArrayEquals(new long[]{2, 3}, output.get(picked.name()).shape());
        assertEquals(inputArr, output.get(stackedBack.name()));
    }

}
