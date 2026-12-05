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

package org.nd4j.linalg.api.ops.impl.shape.tensorops;

import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.factory.Nd4j;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.List;
import java.util.Map;

public abstract class BaseTensorOp extends DynamicCustomOp {

    /**
     * Lazily-created gradient accumulator for ops that own a list's backing storage
     * (see {@link #isListRoot(DifferentialFunction)}): {@link TensorArray} (create_list),
     * {@link UnstackList} in its "brand new list" (1-arg) mode, and -- transitively, via
     * {@link #resolveListRoot(SameDiff, SDVariable)} -- any op that mutates a list owned
     * by one of those roots. Every doDiff() that writes a contribution for a value read
     * out of a list (TensorArrayRead, TensorArrayGather, TensorArrayConcat, PickList)
     * writes into this ONE shared list (one write per originating index/slice, chained
     * through {@link #gradFlow}); every doDiff() that needs the gradient for a value
     * written INTO a list (TensorArrayWrite, TensorArrayScatter, TensorArraySplit,
     * UnstackList) reads back out of this SAME list. Because every writer targets its
     * own slot and (via gradFlow chaining) every write is sequenced after the previous
     * one, the list accumulates gradient contributions correctly without ever summing
     * two list handles with a float "add" -- see {@link #diff(List)}.
     */
    protected TensorArray gradTensorArray;

    /**
     * The "current" reference into {@link #gradTensorArray}: either the gradient list's
     * own root variable (nothing written yet) or the most recent write's own output
     * variable. Chaining every new write through this field guarantees a genuine,
     * well-ordered data-dependency between all writers into the same shared gradient
     * list, regardless of the (unspecified) order in which SameDiff's backward-pass
     * builder differentiates their corresponding forward consumers.
     */
    protected SDVariable gradFlow;

    /**
     * Lazily create (once per backward pass) and return this op's shared gradient
     * TensorArray. Safe to call repeatedly: a stale cache (left over from a previous,
     * already-invalidated {@code createGradFunction()} call on the same forward graph)
     * is detected by comparing owning {@link SameDiff} instances and rebuilt.
     *
     * @param dtype element dtype for the gradient list; only used the first time this
     *              particular (root, backward-pass) pairing is initialized.
     */
    protected TensorArray gradTensorArray(DataType dtype) {
        SameDiff sd = getSameDiff();
        if (gradTensorArray == null || gradTensorArray.getSameDiff() != sd) {
            gradTensorArray = sd.tensorArray(dtype);
            gradFlow = gradTensorArray.getVar();
        }
        return gradTensorArray;
    }

    /**
     * @return the current chained reference into this op's shared gradient TensorArray
     * (see {@link #gradTensorArray}), initializing it with {@code dtype} if needed.
     */
    protected SDVariable gradFlow(DataType dtype) {
        gradTensorArray(dtype);
        return gradFlow;
    }

    /**
     * Record the most recent write into this op's shared gradient TensorArray so the
     * next writer chains after it (see {@link #gradFlow}).
     */
    protected void setGradFlow(SDVariable flow) {
        this.gradFlow = flow;
    }

    /**
     * Resolve the list-root op that owns the backing storage for the list referenced by
     * {@code var}, chasing back through mutators (TensorArrayWrite, TensorArrayScatter,
     * TensorArraySplit, UnstackList in its 2-arg "existing list" mode) via their first
     * ("the list") argument. Mirrors {@link TensorArray#getTensorArray(SameDiff, SDVariable)}
     * but also recognizes list-root ops that are not {@link TensorArray} instances.
     * CloneList is intentionally NOT a root: it is a pure identity pass-through (see
     * {@link CloneList#doDiff(List)}), so resolution continues past it to the real owner,
     * letting every consumer of either the clone or the original share one gradient list.
     *
     * @return the resolved root, or {@code null} if {@code var}'s provenance does not
     * lead back to a recognized list-root op (e.g. an un-tracked placeholder/frame
     * boundary) -- callers must handle that case explicitly.
     */
    public static BaseTensorOp resolveListRoot(SameDiff sd, SDVariable var) {
        DifferentialFunction producer = sd.getVariableOutputOp(var.name());
        if (producer == null) {
            return null;
        }
        if (isListRoot(producer)) {
            return (BaseTensorOp) producer;
        }
        if (!(producer instanceof BaseTensorOp) || producer.args().length == 0) {
            return null;
        }
        return resolveListRoot(sd, producer.args()[0]);
    }

    private static boolean isListRoot(DifferentialFunction op) {
        if (op instanceof TensorArray) {
            return true;
        }
        if (op instanceof UnstackList) {
            //1-arg form creates a brand new list; 2-arg form mutates an existing one.
            return op.args().length == 1;
        }
        return false;
    }

    /**
     * Resolve the element dtype of the list referenced by {@code var}, via its list-root
     * op (see {@link #resolveListRoot}). Several ops need this (TensorArrayRead,
     * TensorArrayGather, TensorArrayConcat, PickList all have an output whose dtype
     * matches the list's element dtype), and {@code var} is frequently not a bare
     * {@link TensorArray} but a chained TensorArrayWrite/TensorArrayScatter/TensorArraySplit
     * output (the shape doDiff()'s gradFlow chaining produces) or an UnstackList-created
     * list - {@link #resolveListRoot} walks back through any such chain to the real root
     * before this method reads its declared element dtype directly off that root. Returns
     * {@code null} if the root cannot be resolved or is a root kind with no declared
     * element dtype; every caller falls back to its own default dtype in that case.
     */
    public static DataType resolveListElementDataType(SameDiff sd, SDVariable var) {
        BaseTensorOp root = resolveListRoot(sd, var);
        if (root instanceof TensorArray) {
            TensorArray list = (TensorArray) root;
            if (!list.isElementTypeFromWrites()) {
                return list.getTensorArrayDataType();
            }
            // A list typed by its writes (create_list without a D_ARG): its elements are typed as the
            // value of a write into it.
            for (DifferentialFunction op : sd.ops()) {
                if (op instanceof TensorArrayWrite && op.args().length >= 3
                        && resolveListRoot(sd, op.arg(0)) == root) {
                    return op.arg(2).dataType();
                }
            }
            return null;
        }
        if (root instanceof UnstackList) {
            return root.arg(0).dataType();
        }
        return null;
    }

    /**
     * Derive a zero-valued, correctly shaped and typed single list element at position
     * {@code idxVar} for the list referenced by {@code listVar}, from the forward graph
     * structure alone: the value argument(s) of whichever op wrote into this list (shapes
     * known via ordinary SameDiff shape inference/graph ops), never the mutable runtime list
     * storage that {@code InferenceSession#getOutputsHelperTensorArrayOps} mutates in place.
     * {@link TensorArrayRemove#doDiff} uses this for the removed position's zero contribution:
     * deriving it from the (possibly empty) accumulated gradient list instead would give a NaN
     * or a shapeless result exactly when the removed element was the list's only element.
     *
     * <p>{@code idxVar} matters for {@link TensorArraySplit}: each chunk's own extent along
     * axis 0 is that chunk's own entry in the split's sizes argument, so the zero template's
     * shape genuinely depends on which position is being asked for (see
     * {@link #zeroSplitElementTemplate}). Every other writer this method recognizes produces
     * same-shaped elements at every position, so the recursive cases that chain through another
     * {@link BaseTensorOp} ({@link TensorArrayRemove}, {@link CloneList}) only need to translate
     * {@code idxVar} into the position it corresponds to in their own listVar argument, not
     * recompute a shape.
     *
     * @return a zero SDVariable with exactly one list element's shape and dtype, or
     * {@code null} if {@code listVar}'s provenance does not lead back to a recognized writer
     * (e.g. an un-tracked placeholder/frame boundary) -- callers must handle that case
     * explicitly, matching {@link #resolveListRoot}'s contract.
     */
    public static SDVariable zeroElementTemplate(SameDiff sd, SDVariable listVar, SDVariable idxVar) {
        DifferentialFunction producer = sd.getVariableOutputOp(listVar.name());
        if (producer == null) {
            return null;
        }
        if (producer instanceof TensorArrayWrite) {
            return sd.zerosLike(producer.arg(2));
        }
        if (producer instanceof TensorArrayScatter) {
            return sd.zerosLike(producer.arg(2)).mean(false, 0);
        }
        if (producer instanceof TensorArraySplit) {
            return zeroSplitElementTemplate(sd, (TensorArraySplit) producer, idxVar);
        }
        if (producer instanceof UnstackList) {
            UnstackList unstackOp = (UnstackList) producer;
            long[] iargs = unstackOp.iArgs();
            long axis = iargs.length > 0 ? iargs[0] : 0;
            SDVariable input = unstackOp.args().length == 1 ? unstackOp.arg(0) : unstackOp.arg(1);
            return sd.zerosLike(input).mean(false, axis);
        }
        if (producer instanceof TensorArrayRemove) {
            //listVar's position idxVar was shifted down by one, relative to producer's own
            //listVar (producer.arg(0)), for every position >= producer's own removal index
            //(see TensorArrayRemove#doDiff's shiftedIdx, the forward-direction counterpart of
            //this same remap). Un-shifting idxVar before recursing keeps walking back through
            //chained removals to the writer that actually shapes the element at that position.
            SDVariable earlierIdx = producer.arg(1);
            DataType idxDtype = idxVar.dataType();
            SDVariable shiftedIdx = idxVar.add(idxVar.gte(earlierIdx).castTo(idxDtype));
            return zeroElementTemplate(sd, producer.args()[0], shiftedIdx);
        }
        if (producer instanceof CloneList) {
            //CloneList is a pure identity pass-through (see CloneList#doDiff): position
            //idxVar in the clone is the same position in the list it clones, so the index
            //carries over unchanged.
            return zeroElementTemplate(sd, producer.args()[0], idxVar);
        }
        return null;
    }

    /**
     * {@link TensorArraySplit}-specific zero template: chunk {@code idxVar}'s shape is
     * {@code [sizesArg[idxVar], value.shape[1:]...]} - same rank as {@code value}, but with a
     * dim-0 extent that varies per position (see {@code InferenceSession}'s TensorArraySplit
     * execution branch, which slices {@code value} by exactly these per-element sizes). Only
     * the SIZE of that chunk is needed here (a zero tensor has no data to locate), so this
     * builds the target shape directly - {@code value}'s own shape with its dim-0 entry
     * replaced by {@code sizesArg}'s entry at {@code idxVar} - and fills it with zeros, rather
     * than slicing any real data out of {@code value} (which would additionally require an
     * offset/cumsum over every earlier chunk's size).
     *
     * <p>{@code sizesArg} is either a literal size-per-element vector (looked up with a single
     * {@code sd.gather}) or, for the "auto-size" split form, a reference to another list whose
     * element sizes are used (matching the same check {@code InferenceSession}'s auto-size
     * execution path makes - {@code sizesArg}'s producer is itself a {@link BaseTensorOp}): in
     * that case {@code sizesArg}'s own element at {@code idxVar} is read with
     * {@link TensorArrayRead} and {@code sd.sizeAt} gives its dimension-0 size, mirroring
     * {@code referenceList.get(i).size(0)} at the corresponding runtime call site.
     */
    private static SDVariable zeroSplitElementTemplate(SameDiff sd, TensorArraySplit producer, SDVariable idxVar) {
        SDVariable value = producer.arg(1);
        SDVariable sizesArg = producer.arg(2);
        SDVariable sizeAtIdx;
        if (sd.getVariableOutputOp(sizesArg.name()) instanceof BaseTensorOp) {
            SDVariable sizeElement = new TensorArrayRead(sd, new SDVariable[]{sizesArg, idxVar}).outputVariable();
            sizeAtIdx = sd.sizeAt(sizeElement, 0);
        } else {
            sizeAtIdx = sd.gather(sizesArg, sd.expandDims(idxVar, 0), 0);
        }
        sizeAtIdx = sizeAtIdx.castTo(DataType.INT64);

        int rank = value.getShape().length;
        long[] dim0Mask = new long[rank];
        dim0Mask[0] = 1L;
        SDVariable isDim0 = sd.constant(Nd4j.createFromArray(dim0Mask)).castTo(DataType.INT64);
        SDVariable notDim0 = sd.constant(1L).castTo(DataType.INT64).sub(isDim0);
        SDVariable fullShape = sd.shape(value).castTo(DataType.INT64);
        SDVariable zeroShape = fullShape.mul(notDim0).add(isDim0.mul(sizeAtIdx));
        return sd.fill(zeroShape, value.dataType(), 0.0);
    }

    /**
     * Override diff() rather than relying on DifferentialFunction's default doDiff()-then-add
     * accumulation (see DifferentialFunction#diff(List), and ExternalErrorsFunction#diff() for
     * the precedent of overriding diff() for non-standard gradient-accumulation semantics).
     * List-handle (TensorArray) gradients are backed by a single, lazily-created, shared
     * gradient TensorArray per list root (see {@link #gradTensorArray}); every writer targets
     * its own slot in that ONE shared list, so unlike ordinary float gradients there is nothing
     * to numerically sum when the same list variable receives multiple contributions. A
     * contribution that is itself a list handle (its producing op is a BaseTensorOp) always
     * wins over one that is not (e.g. the zero placeholder TensorArraySize#doDiff() returns for
     * its non-differentiable list argument, which carries no gradient-list content).
     */
    @Override
    public List<SDVariable> diff(List<SDVariable> i_v1) {
        List<SDVariable> gradVars = doDiff(i_v1);
        if (gradVars == null) {
            throw new IllegalStateException("Error executing diff operation: doDiff returned null for op: " + this.opName());
        }
        SDVariable[] inputVars = variablesExpectingGrads();
        for (int i = 0; i < inputVars.length && i < gradVars.size(); i++) {
            SDVariable inputVar = inputVars[i];
            if (inputVar.getVariableType() == VariableType.CONSTANT) {
                continue;
            }
            SDVariable gradVar = gradVars.get(i);
            if (gradVar == null) {
                continue;
            }
            SDVariable existing = inputVar.hasGradient() ? inputVar.getGradient() : null;
            SDVariable toRegister = gradVar;
            if (existing != null) {
                boolean newIsListHandle = isListHandle(gradVar);
                boolean existingIsListHandle = isListHandle(existing);
                if (!newIsListHandle && existingIsListHandle) {
                    //Keep the real list-handle already registered - this contribution
                    //carries no gradient-list information (e.g. TensorArraySize).
                    toRegister = existing;
                }
                //Otherwise: a new list-handle contribution always wins (it is sequenced
                //after - and therefore already includes - whatever the existing one held,
                //see gradFlow chaining); if neither is a list handle, either is as good as
                //the other (both are non-differentiable zero placeholders).
            }
            sameDiff.setGradientForVariableName(inputVar.name(), toRegister);
        }
        return gradVars;
    }

    private static boolean isListHandle(SDVariable var) {
        SameDiff sd = var.getSameDiff();
        return sd != null && sd.getVariableOutputOp(var.name()) instanceof BaseTensorOp;
    }

    public BaseTensorOp(String name, SameDiff sameDiff, SDVariable[] args){
        super(name, sameDiff, args);
    }
    public BaseTensorOp(SameDiff sameDiff, SDVariable[] args){
        super(null, sameDiff, args);
    }

    public BaseTensorOp(){}

    @Override
    public Op.Type opType() {
        return Op.Type.CUSTOM;
    }


    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op name found for " + opName());
    }

    @Override
    public String toString() {
        return opName();
    }

    @Override
    public void computeArrays() {
        addOutputArgument(Nd4j.scalar(1.0f));
    }

    @Override
    public int getNumOutputs() {
        //1 output in allay cases - sometimes just a dummy output, however
        return 1;
    }

}
