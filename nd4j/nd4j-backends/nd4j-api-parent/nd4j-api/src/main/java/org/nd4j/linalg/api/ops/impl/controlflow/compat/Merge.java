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

package org.nd4j.linalg.api.ops.impl.controlflow.compat;

import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.Op.Type;
import org.nd4j.linalg.factory.Nd4j;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.*;
import java.util.stream.Collectors;

public class Merge extends BaseCompatOp {

    public Merge(SameDiff sd, SDVariable ... inputs) {
        super(sd, inputs);
    }

    public Merge(INDArray... inputs) {
        super(inputs);
    }

    public Merge() {
    }

    /**
     * WARNING: do not change without changing serialization methods
     * See {@link org.nd4j.autodiff.samediff.serde.FlatBuffersMapper#getOpNum(String, Type)}
     *  and {@link org.nd4j.imports.converters.DifferentialFunctionClassHolder#customOpClassForHashAndName(long, String)}
     */
    public static final String OP_NAME = "merge";
    public static final int OP_NUM = 60;


    @Override
    public String opName() {
        return OP_NAME;
    }

    @Override
    public long opHash() {
        return 60L;
    }


    //rnn/TensorArrayStack/TensorArrayGatherV3
    @Override
    public String tensorflowName() {
        return "Merge";
    }

    @Override
    public Type opType() {
        return Type.LOGIC;
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        super.initFromTensorFlow(nodeDef, initWith, attributesForNode, graph);
    }

    @Override
    public int getNumOutputs(){
        return 1;
    }

    /**
     * The gradient reaches the input the predicate selected, and only that one: input {@code i} computed on the
     * {@code side} branch of a Switch on {@code p} gets {@code switch(g, p)[side]}, which exists exactly when that
     * branch ran. An input computed from no Switch at all (a branch of constants) carries no gradient upstream,
     * so it gets zeros. Merges of a while loop never get here: a loop is differentiated as a whole frame.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable g = f1.get(0);
        SDVariable[] in = args();
        List<SDVariable> ret = new ArrayList<>(in.length);
        if (g == null || !in[0].dataType().isFPType()) {
            for (int i = 0; i < in.length; i++) ret.add(null);
            return ret;
        }
        SDVariable[] predicate = new SDVariable[1];
        int[] side = new int[in.length];
        for (int i = 0; i < in.length; i++) {
            SDVariable[] found = new SDVariable[1];
            side[i] = selectingBranch(in[i].name(), found);
            if (side[i] < 0) continue;
            Preconditions.checkState(predicate[0] == null || predicate[0].name().equals(found[0].name()),
                    "Merge %s joins branches selected by two predicates, %s and %s", getOwnName(),
                    predicate[0] == null ? null : predicate[0].name(), found[0].name());
            predicate[0] = found[0];
        }
        SDVariable[] routed = predicate[0] == null ? null : sameDiff.switchOp(g, predicate[0]);
        for (int i = 0; i < in.length; i++) {
            ret.add(side[i] < 0 ? sameDiff.zerosLike(in[i]) : routed[side[i]]);
        }
        return ret;
    }

    /**
     * The branch (Switch output index: 0 false, 1 true) {@code var} is computed on, walking back to the nearest
     * Switch not closed by a Merge on the way; {@code predicateOut[0]} receives that Switch's predicate. A while
     * loop met on the way is passed whole, from its Exits to the values entered into it. Returns -1 when no Switch
     * selects {@code var}.
     */
    private int selectingBranch(String var, SDVariable[] predicateOut) {
        Deque<String> pendingVars = new ArrayDeque<>();
        Deque<Integer> pendingDepths = new ArrayDeque<>();
        pendingVars.push(var);
        pendingDepths.push(0);
        Set<String> seen = new HashSet<>();
        while (!pendingVars.isEmpty()) {
            String v = pendingVars.pop();
            int depth = pendingDepths.pop();
            if (!seen.add(v + "#" + depth)) continue;
            DifferentialFunction producer = sameDiff.getVariableOutputOp(v);
            if (producer == null) continue;
            if (producer instanceof Switch) {
                if (depth == 0) {
                    String[] outs = sameDiff.getOutputsForOp(producer);
                    predicateOut[0] = producer.arg(1);
                    return v.equals(outs[1]) ? 1 : 0;
                }
                pendingVars.push(producer.arg(0).name());
                pendingDepths.push(depth - 1);
                continue;
            }
            if (producer instanceof Exit) {
                String frame = ((Exit) producer).getFrameName();
                for (SameDiffOp op : sameDiff.getOps().values()) {
                    if (op.getOp() instanceof Enter && frame != null
                            && frame.equals(((Enter) op.getOp()).getFrameName())) {
                        pendingVars.push(op.getInputsToOp().get(0));
                        pendingDepths.push(depth);
                    }
                }
                continue;
            }
            int next = producer instanceof Merge ? depth + 1 : depth;
            SDVariable[] args = producer.args();
            if (args == null) continue;
            for (SDVariable a : args) {
                pendingVars.push(a.name());
                pendingDepths.push(next);
            }
        }
        return -1;
    }


    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 1, "Expected at least 1  input data types for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
