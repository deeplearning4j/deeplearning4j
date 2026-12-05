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
package org.nd4j.autodiff.samediff;

import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.autodiff.samediff.serde.FlatBuffersMapper;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.Invoke;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.Enter;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.Exit;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.LoopCond;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.Merge;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.NextIteration;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.Switch;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArray;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayWrite;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Deque;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Gradients of while loops built from the TF-style control flow ops (Enter, Merge, Switch, NextIteration, Exit;
 * {@link ControlFlow#whileLoop}, and imported loops of the same shape).
 *
 * <p>A loop is differentiated as one unit, not op by op: its backward pass is itself a loop that runs the forward
 * iterations in reverse, so no local rule on a single control flow op can produce it. For a frame with loop
 * variables {@code v} (initial values {@code init}), loop invariants {@code x}, condition {@code c} and body
 * {@code f}:
 * <ol>
 *   <li>The condition and the body are lifted out of the frame into sub-functions ({@link #lift}): the body's
 *       gradient is then that sub-function's own gradient function, built by the standard backward pass, so a loop
 *       nested in the body is differentiated the same way, recursively.</li>
 *   <li>A history loop re-runs the forward iterations from {@code init} and records every iteration's loop
 *       variables, {@code v(0) .. v(T)}, in one TensorArray per variable, counting the trip count {@code T}.</li>
 *   <li>A backward loop runs {@code T} times: at step {@code t = T-1 .. 0} it reads {@code v(t)} and applies the
 *       body's vector-Jacobian product through {@link Invoke#doDiff}, giving the loop variables' new gradient
 *       and each invariant's contribution, which is summed over the iterations.</li>
 * </ol>
 * The gradient of each initial value and invariant is then registered on its Enter op through the same
 * accumulation {@link DifferentialFunction#diff} uses.
 */
public final class ControlFlowGradients {

    private ControlFlowGradients() {
    }

    /** One loop variable of a frame: its Enter, Merge, Switch, NextIteration and (if consumed) Exit. */
    public static final class LoopVar {
        public String enterOp;
        public String initVar;
        public String mergeOp;
        public String mergedVar;
        public String switchOp;
        public String trueVar;
        public String falseVar;
        public String nextIterationOp;
        public String bodyOutVar;
        public String exitOp;
        public String exitVar;
    }

    /** One loop invariant: a value entered into the frame once and read on every iteration. */
    public static final class Invariant {
        public String enterOp;
        public String outerVar;
        public String enteredVar;
    }

    /** The structure of one while-loop frame. */
    public static final class LoopFrame {
        public String frameName;
        public final List<LoopVar> loopVars = new ArrayList<>();
        public final List<Invariant> invariants = new ArrayList<>();
        /** The boolean the condition computes (the input of a LoopCond when one is present). */
        public String conditionVar;
        /** Every op of the frame, nested frames included: Enters through Exits. */
        public final Set<String> regionOps = new LinkedHashSet<>();
        /** Every variable produced inside the frame (the Exit outputs are outside it). */
        public final Set<String> regionVars = new LinkedHashSet<>();

        public boolean isExit(String opName) {
            for (LoopVar v : loopVars) if (opName.equals(v.exitOp)) return true;
            return false;
        }
    }

    /**
     * Every while-loop frame of {@code sd}, keyed by frame name. A frame is identified by its Merge ops: the Merge
     * of a loop variable reads the variable's Enter (argument 0) and its NextIteration (argument 1). Loop
     * variables are told from invariants by that structure, never by Enter's isConstant flag, which copies the
     * constness of the entered value (a loop variable initialised from a constant is still a loop variable).
     */
    public static Map<String, LoopFrame> discoverLoopFrames(SameDiff sd) {
        Map<String, LoopFrame> frames = new LinkedHashMap<>();
        Map<String, SameDiffOp> ops = sd.getOps();
        for (SameDiffOp op : ops.values()) {
            if (!(op.getOp() instanceof Merge)) continue;
            List<String> in = op.getInputsToOp();
            if (in == null || in.size() != 2) continue;
            SameDiffOp enter = producer(sd, in.get(0));
            SameDiffOp next = producer(sd, in.get(1));
            if (enter == null || !(enter.getOp() instanceof Enter) || next == null
                    || !(next.getOp() instanceof NextIteration)) {
                continue;
            }
            String frameName = ((Enter) enter.getOp()).getFrameName();
            Preconditions.checkState(frameName != null, "Loop Enter op %s has no frame name", enter.getName());
            LoopFrame frame = frames.computeIfAbsent(frameName, k -> {
                LoopFrame f = new LoopFrame();
                f.frameName = k;
                return f;
            });
            LoopVar v = new LoopVar();
            v.enterOp = enter.getName();
            v.initVar = enter.getInputsToOp().get(0);
            v.mergeOp = op.getName();
            v.mergedVar = op.getOutputsOfOp().get(0);
            v.nextIterationOp = next.getName();
            v.bodyOutVar = next.getInputsToOp().get(0);
            for (String consumer : consumers(sd, v.mergedVar)) {
                SameDiffOp c = ops.get(consumer);
                if (c.getOp() instanceof Switch && v.mergedVar.equals(c.getInputsToOp().get(0))) {
                    v.switchOp = c.getName();
                    v.falseVar = c.getOutputsOfOp().get(0);
                    v.trueVar = c.getOutputsOfOp().get(1);
                    String predicate = c.getInputsToOp().get(1);
                    SameDiffOp predicateProducer = producer(sd, predicate);
                    String condition = predicateProducer != null && predicateProducer.getOp() instanceof LoopCond
                            ? predicateProducer.getInputsToOp().get(0) : predicate;
                    Preconditions.checkState(frame.conditionVar == null || frame.conditionVar.equals(condition),
                            "Loop frame %s switches its variables on two conditions: %s and %s", frameName,
                            frame.conditionVar, condition);
                    frame.conditionVar = condition;
                }
            }
            Preconditions.checkState(v.switchOp != null, "Loop variable merged as %s in frame %s has no Switch",
                    v.mergedVar, frameName);
            for (String consumer : consumers(sd, v.falseVar)) {
                if (ops.get(consumer).getOp() instanceof Exit) {
                    v.exitOp = consumer;
                    v.exitVar = ops.get(consumer).getOutputsOfOp().get(0);
                }
            }
            frame.loopVars.add(v);
        }

        for (LoopFrame frame : frames.values()) {
            Set<String> loopEnters = new LinkedHashSet<>();
            for (LoopVar v : frame.loopVars) loopEnters.add(v.enterOp);
            for (SameDiffOp op : ops.values()) {
                if (op.getOp() instanceof Enter && frame.frameName.equals(((Enter) op.getOp()).getFrameName())
                        && !loopEnters.contains(op.getName())) {
                    Invariant inv = new Invariant();
                    inv.enterOp = op.getName();
                    inv.outerVar = op.getInputsToOp().get(0);
                    inv.enteredVar = op.getOutputsOfOp().get(0);
                    frame.invariants.add(inv);
                }
            }
            collectRegion(sd, frame);
        }

        // A loop nested in a frame's body belongs to that frame whole. Forward reachability from the outer
        // Enters misses the parts of the inner loop that start from values created inside the body (a counter
        // initialised from a constant: its Enter, Merge and condition are reached only from that constant),
        // so each frame absorbs every frame that enters a value its region computes, to a fixpoint (nesting
        // of any depth).
        boolean grown = true;
        while (grown) {
            grown = false;
            for (LoopFrame outer : frames.values()) {
                for (LoopFrame inner : frames.values()) {
                    if (inner == outer || outer.regionOps.containsAll(inner.regionOps)) continue;
                    if (entersValueOf(inner, outer.regionVars)) {
                        outer.regionOps.addAll(inner.regionOps);
                        outer.regionVars.addAll(inner.regionVars);
                        grown = true;
                    }
                }
            }
        }
        return frames;
    }

    /** True when one of {@code frame}'s Enters reads a value of {@code vars}. */
    private static boolean entersValueOf(LoopFrame frame, Set<String> vars) {
        for (LoopVar v : frame.loopVars) if (vars.contains(v.initVar)) return true;
        for (Invariant inv : frame.invariants) if (vars.contains(inv.outerVar)) return true;
        return false;
    }

    /** The frame's ops: everything reachable from its Enter outputs, stopping at (and including) its Exits. */
    private static void collectRegion(SameDiff sd, LoopFrame frame) {
        Set<String> exits = new LinkedHashSet<>();
        Deque<String> pending = new ArrayDeque<>();
        for (LoopVar v : frame.loopVars) {
            if (v.exitOp != null) exits.add(v.exitOp);
            frame.regionOps.add(v.enterOp);
            pending.add(sd.getOps().get(v.enterOp).getOutputsOfOp().get(0));
        }
        for (Invariant inv : frame.invariants) {
            frame.regionOps.add(inv.enterOp);
            pending.add(inv.enteredVar);
        }
        Set<String> seenVars = new LinkedHashSet<>();
        while (!pending.isEmpty()) {
            String var = pending.poll();
            if (!seenVars.add(var)) continue;
            frame.regionVars.add(var);
            for (String consumer : consumers(sd, var)) {
                if (!frame.regionOps.add(consumer)) continue;
                if (exits.contains(consumer)) continue;
                List<String> outs = sd.getOps().get(consumer).getOutputsOfOp();
                if (outs != null) pending.addAll(outs);
            }
        }
    }

    /**
     * Differentiates the loop {@code frame} of {@code sd} and registers the gradient of every floating point
     * initial value and invariant on its Enter op.
     *
     * @param exitGradients the gradient flowing into each loop variable's Exit output, by Exit output name; a loop
     *                      variable missing here (no Exit, or an Exit the loss does not depend on) is seeded with
     *                      zeros
     * @return the names of the values entered into the frame (initial values and invariants), whose producers the
     *         caller continues the backward pass from
     */
    public static List<String> differentiate(SameDiff sd, LoopFrame frame, Map<String, SDVariable> exitGradients) {
        final int n = frame.loopVars.size();
        final int m = frame.invariants.size();
        final String prefix = "loopgrad/" + frame.frameName;

        // The body and condition as functions of (loop variables, invariants).
        List<String> condInputs = new ArrayList<>();
        List<String> bodyInputs = new ArrayList<>();
        List<String> bodyOutputs = new ArrayList<>();
        List<String> fpBodyOutputs = new ArrayList<>();
        boolean[] loopVarIsFp = new boolean[n];
        for (int i = 0; i < n; i++) {
            LoopVar v = frame.loopVars.get(i);
            condInputs.add(v.mergedVar);
            bodyInputs.add(v.trueVar);
            bodyOutputs.add(v.bodyOutVar);
            loopVarIsFp[i] = sd.getVariable(v.initVar).dataType().isFPType();
            if (loopVarIsFp[i]) fpBodyOutputs.add(v.bodyOutVar);
        }
        boolean[] invariantIsFp = new boolean[m];
        for (int j = 0; j < m; j++) {
            Invariant inv = frame.invariants.get(j);
            condInputs.add(inv.enteredVar);
            bodyInputs.add(inv.enteredVar);
            invariantIsFp[j] = sd.getVariable(inv.outerVar).dataType().isFPType();
        }

        String condFnName = prefix + "/cond";
        String bodyFnName = prefix + "/body";
        String bodyVjpFnName = prefix + "/bodyFp";
        List<String> condFnOutputs = new ArrayList<>();
        List<String> bodyFnOutputs = new ArrayList<>();
        List<String> bodyVjpFnOutputs = new ArrayList<>();
        // The condition is built before ControlFlow.whileLoop installs its argument interceptor, so it may read
        // values from outside the frame directly rather than through an Enter: those become inputs too.
        List<String> condOuterReads = new ArrayList<>();
        sd.putSubFunction(condFnName, lift(sd, frame.regionOps, condInputs,
                Collections.singletonList(frame.conditionVar), condFnOutputs, condOuterReads,
                "condition of loop " + frame.frameName));
        condInputs.addAll(condOuterReads);
        List<String> bodyOuterReads = new ArrayList<>();
        sd.putSubFunction(bodyFnName, lift(sd, frame.regionOps, bodyInputs, bodyOutputs, bodyFnOutputs,
                bodyOuterReads, "body of loop " + frame.frameName));
        Preconditions.checkState(bodyOuterReads.isEmpty(), "The body of loop %s reads %s from outside the loop"
                + " without an Enter op; a value read by every iteration must be entered into the frame as a loop"
                + " invariant", frame.frameName, bodyOuterReads);
        sd.putSubFunction(bodyVjpFnName, lift(sd, frame.regionOps, bodyInputs, fpBodyOutputs, bodyVjpFnOutputs,
                bodyOuterReads, "floating point body of loop " + frame.frameName));

        SDVariable[] inits = new SDVariable[n];
        for (int i = 0; i < n; i++) inits[i] = sd.getVariable(frame.loopVars.get(i).initVar);
        SDVariable[] invariants = new SDVariable[m];
        for (int j = 0; j < m; j++) invariants[j] = sd.getVariable(frame.invariants.get(j).outerVar);
        final int r = condOuterReads.size();
        SDVariable[] outerReads = new SDVariable[r];
        for (int k = 0; k < r; k++) outerReads[k] = sd.getVariable(condOuterReads.get(k));
        final String[] fnInputNames = bodyInputs.toArray(new String[0]);
        final String[] condFnInputNames = condInputs.toArray(new String[0]);

        // History: v(0) at index 0, then each iteration's result at its index, so the arrays hold v(0) .. v(T)
        // and are never empty, even for a loop that does not iterate. The loop variables are
        // [t, v.., flow.., x.., c..]: the invariants x and the condition's outer reads c ride along unchanged, so
        // the condition (which whileLoop builds outside its argument interceptor) reads only loop variables.
        SDVariable zero = sd.constant(prefix + "/zero", Nd4j.scalar(0L));
        TensorArray[] history = new TensorArray[n];
        final int carried = 1 + 2 * n;
        SDVariable[] historyVars = new SDVariable[carried + m + r];
        historyVars[0] = zero;
        for (int i = 0; i < n; i++) {
            // Typed by the values it records (the declared dtype of a loop variable is not what runs when a
            // placeholder upstream is fed another dtype; SameDiff does not coerce placeholders).
            history[i] = new TensorArray(sd);
            history[i].outputVariables();
            historyVars[1 + i] = inits[i];
            historyVars[1 + n + i] = new TensorArrayWrite(sd,
                    new SDVariable[]{history[i].getVar(), zero, inits[i], history[i].getVar()}).outputVariable();
        }
        System.arraycopy(invariants, 0, historyVars, carried, m);
        System.arraycopy(outerReads, 0, historyVars, carried + m, r);
        SDVariable[] historyOut = sd.whileLoop(prefix + "/history", historyVars,
                (s, vars) -> {
                    SDVariable[] in = concat(Arrays.copyOfRange(vars, 1, 1 + n),
                            Arrays.copyOfRange(vars, carried, carried + m + r));
                    return s.invoke(Invoke.InvokeParams.builder()
                            .functionName(condFnName)
                            .inputs(in)
                            .subGraphInputVarNames(condFnInputNames)
                            .subGraphOutputVarNames(condFnOutputs.toArray(new String[0]))
                            .build())[0];
                },
                (s, vars) -> {
                    SDVariable[] in = concat(Arrays.copyOfRange(vars, 1, 1 + n),
                            Arrays.copyOfRange(vars, carried, carried + m));
                    SDVariable[] next = s.invoke(Invoke.InvokeParams.builder()
                            .functionName(bodyFnName)
                            .inputs(in)
                            .subGraphInputVarNames(fnInputNames)
                            .subGraphOutputVarNames(bodyFnOutputs.toArray(new String[0]))
                            .build());
                    SDVariable t = vars[0].add(1);
                    SDVariable[] out = new SDVariable[vars.length];
                    out[0] = t;
                    for (int i = 0; i < n; i++) {
                        out[1 + i] = next[i];
                        out[1 + n + i] = new TensorArrayWrite(s, new SDVariable[]{history[i].getVar(), t, next[i],
                                vars[1 + n + i]}).outputVariable();
                    }
                    System.arraycopy(vars, carried, out, carried, m + r);
                    return out;
                });
        SDVariable tripCount = historyOut[0];
        SDVariable[] stacked = new SDVariable[n];
        for (int i = 0; i < n; i++) stacked[i] = history[i].stack(historyOut[1 + n + i]);

        // Backward: t = T .. 1, reading v(t-1), applying the body's vector-Jacobian product.
        List<Integer> fpLoopVars = new ArrayList<>();
        for (int i = 0; i < n; i++) if (loopVarIsFp[i]) fpLoopVars.add(i);
        List<Integer> fpInvariants = new ArrayList<>();
        for (int j = 0; j < m; j++) if (invariantIsFp[j]) fpInvariants.add(j);
        final int nFp = fpLoopVars.size();
        final int mFp = fpInvariants.size();

        SDVariable[] backwardVars = new SDVariable[1 + nFp + mFp];
        backwardVars[0] = tripCount;
        for (int k = 0; k < nFp; k++) {
            LoopVar v = frame.loopVars.get(fpLoopVars.get(k));
            SDVariable seed = v.exitVar != null ? exitGradients.get(v.exitVar) : null;
            backwardVars[1 + k] = seed != null ? seed : sd.zerosLike(v.exitVar != null
                    ? sd.getVariable(v.exitVar) : inits[fpLoopVars.get(k)]);
        }
        for (int k = 0; k < mFp; k++) backwardVars[1 + nFp + k] = sd.zerosLike(invariants[fpInvariants.get(k)]);

        // With no floating point loop variable no gradient flows through the loop at all (the loss reads the loop
        // only through its Exits), so every invariant's gradient is the zero it starts at.
        SDVariable[] backwardOut = backwardVars;
        if (nFp > 0) {
            backwardOut = sd.whileLoop(prefix + "/backward", backwardVars,
                    (s, vars) -> vars[0].gt(0),
                    (s, vars) -> {
                        SDVariable t = vars[0].sub(1);
                        SDVariable[] in = new SDVariable[n + m];
                        for (int i = 0; i < n; i++) in[i] = s.gather(stacked[i], t, 0);
                        System.arraycopy(invariants, 0, in, n, m);
                        SDVariable[] fwd = s.invoke(Invoke.InvokeParams.builder()
                                .functionName(bodyVjpFnName)
                                .inputs(in)
                                .subGraphInputVarNames(fnInputNames)
                                .subGraphOutputVarNames(bodyVjpFnOutputs.toArray(new String[0]))
                                .build());
                        Invoke vjp = (Invoke) s.getVariableOutputOp(fwd[0].name());
                        List<SDVariable> seeds = new ArrayList<>(nFp);
                        for (int k = 0; k < nFp; k++) seeds.add(vars[1 + k]);
                        List<SDVariable> grads = vjp.doDiff(seeds);
                        SDVariable[] out = new SDVariable[1 + nFp + mFp];
                        out[0] = t;
                        for (int k = 0; k < nFp; k++) out[1 + k] = grads.get(fpLoopVars.get(k));
                        for (int k = 0; k < mFp; k++) {
                            out[1 + nFp + k] = vars[1 + nFp + k].add(grads.get(n + fpInvariants.get(k)));
                        }
                        return out;
                    });
        }

        // Register the results on the Enter ops, the same way any op's input gradients are accumulated.
        List<String> entered = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            LoopVar v = frame.loopVars.get(i);
            entered.add(v.initVar);
            int k = fpLoopVars.indexOf(i);
            if (k >= 0) {
                sd.getOps().get(v.enterOp).getOp().accumulateInputGradients(
                        Collections.singletonList(backwardOut[1 + k]));
            }
        }
        for (int j = 0; j < m; j++) {
            Invariant inv = frame.invariants.get(j);
            entered.add(inv.outerVar);
            int k = fpInvariants.indexOf(j);
            if (k >= 0) {
                sd.getOps().get(inv.enterOp).getOp().accumulateInputGradients(
                        Collections.singletonList(backwardOut[1 + nFp + k]));
            }
        }
        return entered;
    }

    /**
     * Copies the ops of {@code regionOps} computing {@code outputs} from {@code inputs} out of {@code src} into a
     * new function whose placeholders are {@code inputs} (same names). Constants the slice reads are copied with
     * their arrays. Any other value it reads that the region does not compute (a value from outside the frame,
     * read without an Enter) becomes a further placeholder, reported in {@code outerReadsOut}. An output that is
     * itself an input is published through an identity op, since a function output must be computed.
     *
     * @param outputNamesOut receives the function's output names, in the order of {@code outputs}
     * @param outerReadsOut  receives the further inputs, in the order the function takes them after {@code inputs}
     */
    static SameDiff lift(SameDiff src, Set<String> regionOps, List<String> inputs, List<String> outputs,
                         List<String> outputNamesOut, List<String> outerReadsOut, String what) {
        Set<String> boundary = new LinkedHashSet<>(inputs);
        Set<String> sliceOps = new LinkedHashSet<>();
        Set<String> constants = new LinkedHashSet<>();
        Set<String> outerReads = new LinkedHashSet<>();
        Deque<String> pending = new ArrayDeque<>(outputs);
        Set<String> seen = new LinkedHashSet<>();
        while (!pending.isEmpty()) {
            String var = pending.poll();
            if (boundary.contains(var) || !seen.add(var)) continue;
            Variable v = src.getVariables().get(var);
            Preconditions.checkState(v != null, "Lifting the %s: variable %s does not exist", what, var);
            String producer = v.getOutputOfOp();
            if (producer == null && v.getVariable().getVariableType() == VariableType.CONSTANT) {
                constants.add(var);
                continue;
            }
            // An op outside the region is copied only when it computes from constants alone (a constant
            // expression built inside the body is not reachable from the frame's Enters); anything else it
            // computes is a value of the enclosing frame.
            if (producer == null || (!regionOps.contains(producer)
                    && !constantExpression(src, var, new HashMap<>()))) {
                outerReads.add(var);
                continue;
            }
            if (!sliceOps.add(producer)) continue;
            SameDiffOp op = src.getOps().get(producer);
            if (op.getInputsToOp() != null) pending.addAll(op.getInputsToOp());
        }
        outerReadsOut.addAll(outerReads);

        SameDiff fn = SameDiff.create();
        // The functions the copied ops invoke; never src's own gradient function, which would make the lifted
        // function look already differentiated.
        for (String name : src.definedFunctionNames()) {
            if (!SameDiff.GRAD_FN_KEY.equals(name)) fn.putSubFunction(name, src.getFunction(name));
        }
        List<String> placeholders = new ArrayList<>(inputs);
        placeholders.addAll(outerReads);
        for (String in : placeholders) {
            if (fn.hasVariable(in)) continue;
            SDVariable v = src.getVariable(in);
            fn.placeHolder(in, v.dataType(), v.getShape());
        }
        for (String constant : constants) {
            INDArray arr = src.getVariable(constant).getArr();
            Preconditions.checkState(arr != null, "Lifting the %s: constant %s has no array", what, constant);
            fn.constant(constant, arr.dup());
        }
        // Copied the way SameDiff#invokeGraphOn copies ops: full serialization, so an op's scalar and array state
        // (ScalarOp operands, array properties) is carried over; the clone-context overload drops it.
        Map<String, Integer> reverseMap = new HashMap<>();
        int variableIndex = 0;
        for (Variable v : src.getVariables().values()) reverseMap.put(v.getName(), variableIndex++);
        // Insertion order of src's ops is a valid order for every non-cyclic dependency.
        for (SameDiffOp op : src.getOps().values()) {
            if (!sliceOps.contains(op.getName())) continue;
            for (String out : op.getOutputsOfOp()) {
                if (fn.hasVariable(out)) continue;
                SDVariable v = src.getVariable(out);
                fn.addVariable(new SDVariable(out, VariableType.ARRAY, fn, v.getShape(), v.dataType()));
            }
        }
        for (SameDiffOp op : src.getOps().values()) {
            if (!sliceOps.contains(op.getName())) continue;
            DifferentialFunction original = op.getOp();
            DifferentialFunction clone;
            try {
                clone = FlatBuffersMapper.cloneViaSerialize(src, original, reverseMap);
            } catch (Exception e) {
                throw new IllegalStateException("Lifting the " + what + ": could not copy op " + op.getName(), e);
            }
            clone.setOwnName(op.getName());
            clone.setSameDiff(fn);
            fn.addArgsFor(op.getInputsToOp().toArray(new String[0]), clone);
            fn.addOutgoingFor(op.getOutputsOfOp().toArray(new String[0]), clone);
            if (op.getControlDeps() != null) {
                // Ordering constraints survive only among the values the function itself holds.
                List<String> deps = new ArrayList<>();
                for (String dep : op.getControlDeps()) if (fn.hasVariable(dep)) deps.add(dep);
                if (!deps.isEmpty()) fn.getOps().get(op.getName()).setControlDeps(deps);
            }
            clone.configureWithSameDiff(fn);
        }
        for (String out : outputs) {
            if (boundary.contains(out)) {
                SDVariable published = fn.identity(out + "/out", fn.getVariable(out));
                outputNamesOut.add(published.name());
            } else {
                outputNamesOut.add(out);
            }
        }
        return fn;
    }

    /** True when {@code var} is a constant, or computed (transitively) from constants and input-less ops alone. */
    private static boolean constantExpression(SameDiff sd, String var, Map<String, Boolean> memo) {
        Boolean known = memo.get(var);
        if (known != null) return known;
        memo.put(var, Boolean.FALSE);
        Variable v = sd.getVariables().get(var);
        boolean result;
        if (v == null) {
            result = false;
        } else if (v.getOutputOfOp() == null) {
            result = v.getVariable().getVariableType() == VariableType.CONSTANT;
        } else {
            SameDiffOp op = sd.getOps().get(v.getOutputOfOp());
            result = !(op.getOp() instanceof Enter) && !(op.getOp() instanceof Merge)
                    && !(op.getOp() instanceof Switch) && !(op.getOp() instanceof Exit)
                    && !(op.getOp() instanceof NextIteration);
            if (result && op.getInputsToOp() != null) {
                for (String in : op.getInputsToOp()) {
                    if (!constantExpression(sd, in, memo)) {
                        result = false;
                        break;
                    }
                }
            }
        }
        memo.put(var, result);
        return result;
    }

    private static SDVariable[] concat(SDVariable[] a, SDVariable[] b) {
        SDVariable[] out = new SDVariable[a.length + b.length];
        System.arraycopy(a, 0, out, 0, a.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }

    private static SameDiffOp producer(SameDiff sd, String var) {
        Variable v = sd.getVariables().get(var);
        if (v == null || v.getOutputOfOp() == null) return null;
        return sd.getOps().get(v.getOutputOfOp());
    }

    private static List<String> consumers(SameDiff sd, String var) {
        Variable v = sd.getVariables().get(var);
        if (v == null || v.getInputsForOp() == null) return Collections.emptyList();
        return v.getInputsForOp();
    }

    /** True when {@code type} carries gradients. */
    static boolean differentiable(DataType type) {
        return type != null && type.isFPType();
    }
}
