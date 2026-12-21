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

package org.nd4j.autodiff.samediff.execution;

import java.util.Arrays;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.OpTraits;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.framework.device.DevicePinPolicy;
import org.nd4j.linalg.framework.device.DevicePinning;
import org.nd4j.linalg.api.ops.BaseBroadcastBoolOp;
import org.nd4j.linalg.api.ops.BaseBroadcastOp;
import org.nd4j.linalg.api.ops.BaseIndexAccumulation;
import org.nd4j.linalg.api.ops.BaseReduceBoolOp;
import org.nd4j.linalg.api.ops.BaseReduceFloatOp;
import org.nd4j.linalg.api.ops.BaseReduceLongOp;
import org.nd4j.linalg.api.ops.BaseReduceOp;
import org.nd4j.linalg.api.ops.BaseReduceSameOp;
import org.nd4j.linalg.api.ops.BaseOp;
import org.nd4j.linalg.api.ops.BaseScalarBoolOp;
import org.nd4j.linalg.api.ops.BaseScalarOp;
import org.nd4j.linalg.api.ops.BroadcastOp;
import org.nd4j.linalg.api.ops.BaseTransformAnyOp;
import org.nd4j.linalg.api.ops.BaseTransformBoolOp;
import org.nd4j.linalg.api.ops.BaseTransformFloatOp;
import org.nd4j.linalg.api.ops.BaseTransformSameOp;
import org.nd4j.linalg.api.ops.BaseTransformStrictOp;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.BaseTensorOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.reduce3.BaseReduce3Op;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.ops.random.BaseRandomOp;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.ExternalErrorsFunction;
import org.nd4j.linalg.api.ops.custom.Invoke;
import org.nd4j.linalg.api.ops.impl.transforms.same.Identity;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Broadcast;
import org.nd4j.linalg.factory.Nd4j;

import java.util.*;

/**
 * Compiles a {@link DynamicShapePlan} from a {@link ForwardExecutionDAG}.
 *
 * <p>The compilation pipeline:</p>
 * <ol>
 *   <li>Filter execution order to actual ops (skip VARIABLE_INIT, PLACEHOLDER_SET)</li>
 *   <li>Build index maps for constants/variables/placeholders (external inputs)</li>
 *   <li>Assign sequential flat output slot indices per op output variable</li>
 *   <li>Build input wiring: look up each input variable in varToOutputIdx / external index maps</li>
 *   <li>Compute liveness: for each output slot, find last consumer step</li>
 *   <li>Build releaseAtStep[][] from liveness analysis</li>
 *   <li>Pre-allocate OpContext pool</li>
 *   <li>Return null if control flow ops detected (fall back to standard path)</li>
 * </ol>
 *
 * @see DynamicShapePlan
 * @see DynamicShapeSlot
 * @see DynamicShapePlanExecutor
 */
@Slf4j
public class DynamicShapePlanCompiler {

    /** Marker prefix {@link #expandInvokes} uses (followed by a per-call sequence number and a
     *  closing {@code "$"}) when splicing a non-aliased sub-function-local name into the parent
     *  plan. Shared with {@link #stripInvokePrefix} so the construction and stripping sides can
     *  never drift apart. */
    static final String INVOKE_PREFIX_MARKER = "__invoke$";

    /**
     * A legacy broadcast op's axes as the native wrapper reads them: the op's declared dimensions,
     * or, for an implicit broadcast, the axes its operands' static shapes imply (the derivation
     * {@link BroadcastOp#getDimension()} makes from bound arrays), normalized against x's rank as the
     * eager route's dimensions are. Null when an implicit broadcast's shapes are not known.
     */
    private static long[] broadcastAxes(BroadcastOp op) {
        long[] dims = op.getDimension();
        SDVariable[] args = ((DifferentialFunction) op).args();
        long[] xShape = args.length > 0 ? args[0].getShape() : null;
        if (dims == null) {
            long[] yShape = args.length > 1 ? args[1].getShape() : null;
            if (xShape == null || yShape == null) return null;
            // A dynamic extent (-1) implies no axis; only fully static shapes decide one.
            for (long extent : xShape) if (extent < 0) return null;
            for (long extent : yShape) if (extent < 0) return null;
            dims = Shape.getBroadcastDimensions(xShape, yShape);
        }
        return xShape == null ? dims : Broadcast.normalizeBroadcastDimensions(xShape.length, dims);
    }

    /**
     * A legacy scalar op's tArgs: the scalar at tArg 0, then -- for a functor that reads its
     * extraParams (the condition family: ScalarCompareAndSet, ScalarMatchCondition) -- its
     * extraArgs at tArgs[1..], the same params the eager route passes through
     * extraArgsDataBuff and the flat-graph compiler packs (NativePlanCompiler). A scalar op that
     * only mirrors its scalar into extraArgs (LeakyReLU, Pow, Step, ...) keeps the single tArg.
     */
    private static double[] scalarThenFunctorParams(double scalar, BaseOp op) {
        Object[] extras = op.extraArgsAreConditionParams() ? op.extraArgs() : null;
        if (extras == null || extras.length == 0) return new double[] {scalar};
        double[] packed = new double[extras.length + 1];
        packed[0] = scalar;
        for (int i = 0; i < extras.length; i++)
            packed[i + 1] = extras[i] instanceof Number ? ((Number) extras[i]).doubleValue() : 0.0;
        return packed;
    }

    /**
     * Copy the framework shape-info buffers declared by an op into plan-owned metadata.
     * This is used only for zero-input slots, where there is no runtime tensor shape for
     * the native shape function to inspect.
     */
    private static long[][] copyStaticOutputShapeInfos(DifferentialFunction op, int expectedOutputs) {
        List<DataBuffer> outputShapes = op.calculateOutputShape();
        if (outputShapes == null || outputShapes.size() != expectedOutputs) {
            return null;
        }

        long[][] result = new long[expectedOutputs][];
        for (int output = 0; output < expectedOutputs; output++) {
            DataBuffer shapeInfo = outputShapes.get(output);
            if (shapeInfo == null || shapeInfo.length() <= 0 || shapeInfo.length() > Integer.MAX_VALUE) {
                return null;
            }

            result[output] = new long[(int) shapeInfo.length()];
            for (int element = 0; element < result[output].length; element++) {
                result[output][element] = shapeInfo.getLong(element);
            }
        }
        return result;
    }

    private DynamicShapePlanCompiler() {}

    /** A while loop's Merge: a NextIteration produces one of its inputs. */
    private static boolean isLoopMerge(DynamicShapeSlot[] slots, int step, Map<Integer, Integer> stepOfOutputSlot) {
        if (slots[step].getControlFlowType() != DynamicShapeSlot.CF_MERGE) return false;
        for (int input : slots[step].getInputSourceIndices()) {
            Integer producer = stepOfOutputSlot.get(input);
            if (producer != null && slots[producer].getControlFlowType() == DynamicShapeSlot.CF_NEXT_ITERATION) {
                return true;
            }
        }
        return false;
    }

    /** Result of {@link #inlineInvokes(List)}: the flattened execution order (an invoked
     *  sub-function's own while loop, if it has one, is already structured against its own
     *  execution DAG and spliced in as one contiguous, frame-rebased block — see
     *  {@link #expandInvokes} — so there is nothing left for the caller to gate on here) and
     *  the owning-SameDiff map for sub-function constants/variables spliced into the plan. */
    private static final class InlineResult {
        final List<ExecutionNode> executionOrder;
        final Map<String, SameDiff> externalInputOwners;

        InlineResult(List<ExecutionNode> executionOrder, Map<String, SameDiff> externalInputOwners) {
            this.executionOrder = executionOrder;
            this.externalInputOwners = externalInputOwners;
        }
    }

    /**
     * Resolve the sub-graph output names an {@code invoke} node exposes, matching the exact
     * fallback chain {@link Invoke#doInvoke} uses when mapping sub-graph outputs back to the
     * invoke node's own declared outputs.
     */
    private static List<String> resolveSubGraphOutputNames(Invoke invoke) {
        String[] subGraphOutputNames = invoke.getSubGraphOutputVarNames();
        if (subGraphOutputNames == null) {
            subGraphOutputNames = invoke.getOutputVarNames();
        }
        if (subGraphOutputNames == null) {
            SDVariable[] outputs = invoke.outputVariables();
            subGraphOutputNames = new String[outputs.length];
            for (int i = 0; i < outputs.length; i++) {
                subGraphOutputNames[i] = outputs[i].name();
            }
        }
        return Arrays.asList(subGraphOutputNames);
    }

    /**
     * Map of sub-graph placeholder name (as declared inside the invoked function) to the
     * parent-level variable name actually feeding that input, matching
     * {@code Invoke.doInvoke}'s {@code inputMap.put(subGraphInputNames[i], placeHolders.get(op.argNames()[i]))}.
     */
    private static Map<String, String> buildInputAlias(Invoke invoke, ExecutionNode node) {
        Map<String, String> inputAlias = new HashMap<>();
        String[] subGraphInputNames = invoke.getSubGraphInputVarNames();
        if (subGraphInputNames == null) {
            subGraphInputNames = invoke.getInputVarNames();
        }
        List<String> parentInputs = node.getInputVariables();
        if (subGraphInputNames == null) {
            // doInvoke's own fallback: the invoke node's declared argument names double as
            // the sub-graph's placeholder names when neither override is set.
            subGraphInputNames = parentInputs.toArray(new String[0]);
        }
        for (int i = 0; i < subGraphInputNames.length && i < parentInputs.size(); i++) {
            inputAlias.put(subGraphInputNames[i], parentInputs.get(i));
        }
        return inputAlias;
    }

    /** Map of sub-graph output name to the invoke node's own declared output variable name. */
    private static Map<String, String> buildOutputAlias(List<String> subGraphOutputNames, ExecutionNode node) {
        Map<String, String> outputAlias = new HashMap<>();
        List<String> parentOutputs = node.getOutputVariables();
        for (int i = 0; i < subGraphOutputNames.size() && i < parentOutputs.size(); i++) {
            outputAlias.put(subGraphOutputNames.get(i), parentOutputs.get(i));
        }
        return outputAlias;
    }

    /**
     * Rename a sub-function-local variable name for splicing into the parent plan: an
     * input/output alias maps straight through to the parent-level name it stands for;
     * everything else is a genuine sub-function-local name and is prefixed for collision
     * safety and recorded as owned by {@code subFn} so {@link DynamicShapePlanExecutor}
     * resolves its live value against the instance that actually owns it. If the name was
     * already a known external owned by a deeper nesting level (nested invoke), that owner
     * is carried forward unchanged instead of being reattributed to this level's {@code subFn}.
     */
    private static String renameOne(String name, Map<String, String> alias, String prefix,
                                     SameDiff subFn, Map<String, SameDiff> owners) {
        String mapped = alias.get(name);
        if (mapped != null) {
            return mapped;
        }
        String renamed = prefix + name;
        SameDiff existingOwner = owners.get(name);
        owners.put(renamed, existingOwner != null ? existingOwner : subFn);
        return renamed;
    }

    private static List<String> renameAll(List<String> names, Map<String, String> alias, String prefix,
                                           SameDiff subFn, Map<String, SameDiff> owners) {
        List<String> renamed = new ArrayList<>(names.size());
        for (String name : names) {
            renamed.add(renameOne(name, alias, prefix, subFn, owners));
        }
        return renamed;
    }

    /**
     * Rebase a sub-function node's frame chain onto the invoke node's own frame: an invoke
     * inside a while body must keep its inlined nodes inside that same loop block so
     * {@link InferenceSession#loopStructuredOrder} and the native loop restart keep the loop
     * intact, while a sub-function's own internal control flow (if it has any) stays nested
     * underneath instead of being discarded. {@code prefix} (the same per-invoke-call-site
     * {@code "__invoke$<seq>$"} prefix applied to variable/op names) is also applied to every
     * frame name on the chain: two different invoke call sites to the SAME sub-function (or a
     * sub-function invoked twice at different points) can otherwise rebase to the exact same
     * {@code FrameInfo} value (frame name + iteration + parent chain are compared by
     * {@code equals()}, not by instance identity), which would make the native executor treat
     * two logically independent loop instances as one shared loop.
     */
    private static FrameInfo rebaseFrame(FrameInfo original, FrameInfo newRoot, String prefix) {
        if (original == null || original.equals(FrameInfo.OUTER_FRAME)) {
            return newRoot;
        }
        return new FrameInfo(prefix + original.getFrameName(), original.getIteration(),
                rebaseFrame(original.getParentFrame(), newRoot, prefix));
    }

    /**
     * Recursively replace every {@code invoke} node in {@code nodes} with the invoked
     * function's own (recursively inlined) ops, renamed in place. {@code activeStack} tracks
     * the SameDiff function instances currently being expanded (by identity, since the same
     * function name can be locally defined differently per owning instance) to detect a
     * cyclic invoke chain: {@code Invoke.doInvoke} calls {@code SameDiff.output(...)}
     * unconditionally with no recursion limit, so a cycle with no terminating branch cannot
     * run on the standard execution path either — it is reported as a hard
     * {@link IllegalStateException} naming the cycle instead of silently falling back.
     */
    private static List<ExecutionNode> expandInvokes(List<ExecutionNode> nodes, Set<SameDiff> activeStack,
                                                       List<String> namePath, Map<String, SameDiff> owners,
                                                       int[] seq) {
        List<ExecutionNode> result = new ArrayList<>(nodes.size());
        for (ExecutionNode node : nodes) {
            DifferentialFunction op = node.getOperation();
            if (!(op instanceof Invoke)) {
                result.add(node);
                continue;
            }
            Invoke invoke = (Invoke) op;
            String functionName = invoke.getFunctionName();
            SameDiff owningSd = invoke.getSameDiff();
            SameDiff subFn = owningSd != null ? owningSd.getFunction(functionName) : null;
            if (subFn == null) {
                throw new IllegalStateException("DSP compile: invoke op '" + node.getOperationName() +
                        "' references function '" + functionName + "' which is not defined on its " +
                        "owning SameDiff instance. Cannot inline or execute this graph.");
            }
            if (!activeStack.add(subFn)) {
                namePath.add(functionName);
                throw new IllegalStateException("DSP compile: invoke cycle detected: " +
                        String.join(" -> ", namePath) + ". Invoke.doInvoke() calls SameDiff.output() " +
                        "unconditionally with no recursion limit, so this graph cannot terminate on the " +
                        "standard execution path either; it must be broken with a conditional " +
                        "(Switch/If) before it can be compiled or executed.");
            }
            namePath.add(functionName);
            try {
                List<String> subGraphOutputNames = resolveSubGraphOutputNames(invoke);
                ForwardExecutionDAG subDag = new ForwardExecutionDAGBuilder(subFn).buildForwardDAG(subGraphOutputNames);
                // Classify (VARIABLE_INIT/PLACEHOLDER_SET filtered, EEF converted to an
                // identity slot) and, if the sub-function has its own while loop, structure it
                // against subDag -- the EXACT same classifyExecutionOrder/loopStructuredOrder
                // pipeline compile() runs on the top-level graph, just scoped to subFn's own
                // execution DAG and names. Doing this now, before recursing/renaming, is what
                // lets a while loop entirely inside an invoked function come out as one
                // contiguous, correctly-ordered block: loopStructuredOrder only ever reorders
                // list position (it does not rename anything), so that block position survives
                // the rename-and-splice loop below unchanged.
                ClassifyResult subClassified = classifyExecutionOrder(subDag.getExecutionOrder());
                List<ExecutionNode> subOpNodes = subClassified.opNodes;
                if (subClassified.hasControlFlow) {
                    subOpNodes = InferenceSession.loopStructuredOrder(subDag, subOpNodes);
                }
                List<ExecutionNode> subExpanded = expandInvokes(subOpNodes, activeStack, namePath, owners, seq);

                String prefix = INVOKE_PREFIX_MARKER + (seq[0]++) + "$";
                Map<String, String> inputAlias = buildInputAlias(invoke, node);
                Map<String, String> outputAlias = buildOutputAlias(subGraphOutputNames, node);
                // Pre-scan which sub-function variable names are actually produced by an op inside
                // subExpanded. A pass-through output (a variable that is both an input and an output
                // of the sub-function with no producing op inside it — e.g. loop variables in
                // SDVariable.get()/put()) is materialized AFTER subExpanded by a synthetic identity$
                // op below; overwriting inputAlias with outputAlias for such names caused ops inside
                // subExpanded to forward-reference that trailing identity$ slot instead of reading
                // the live inputAlias value.
                Set<String> producedBySubOps = new HashSet<>();
                for (ExecutionNode subNode : subExpanded) {
                    if (subNode.getOperation() != null) {
                        producedBySubOps.addAll(subNode.getOutputVariables());
                    }
                }
                Map<String, String> alias = new HashMap<>(inputAlias);
                for (Map.Entry<String, String> outEntry : outputAlias.entrySet()) {
                    if (producedBySubOps.contains(outEntry.getKey())) {
                        alias.put(outEntry.getKey(), outEntry.getValue());
                    }
                }
                FrameInfo targetFrame = node.getFrameInfo();

                Set<String> producedByOp = new HashSet<>();
                for (ExecutionNode subNode : subExpanded) {
                    DifferentialFunction subOp = subNode.getOperation();
                    if (subOp == null) {
                        // Sub-function VARIABLE_INIT/PLACEHOLDER_SET bookkeeping node — no
                        // executable op. Step 4's existing "last resort external" fallback
                        // discovers leaf constants/variables/placeholders generically when
                        // first referenced as an input; the pass-through-output case (the
                        // sub-function returns one of these names directly) is handled below.
                        continue;
                    }
                    List<String> renamedInputs = renameAll(subNode.getInputVariables(), alias, prefix, subFn, owners);
                    List<String> renamedOutputs = renameAll(subNode.getOutputVariables(), alias, prefix, subFn, owners);
                    producedByOp.addAll(subNode.getOutputVariables());
                    result.add(new ExecutionNode(
                            prefix + subNode.getOperationName(),
                            subOp,
                            renamedInputs,
                            renamedOutputs,
                            new HashSet<>(),
                            subNode.getNodeType(),
                            rebaseFrame(subNode.getFrameInfo(), targetFrame, prefix)));
                }

                // A declared sub-graph output not produced by any op is a raw pass-through of
                // a leaf constant/variable/placeholder (the sub-function returns one of its
                // own weights, or one of its own call-site inputs, unchanged). Splice in an
                // identity so it still gets a normal output slot instead of silently missing
                // one — the same mechanism used for ExternalErrorsFunction below.
                for (int i = 0; i < subGraphOutputNames.size(); i++) {
                    String subOutName = subGraphOutputNames.get(i);
                    if (producedByOp.contains(subOutName)) {
                        continue;
                    }
                    String parentOutName = node.getOutputVariables().get(i);
                    String sourceName = inputAlias.get(subOutName);
                    if (sourceName == null) {
                        sourceName = prefix + subOutName;
                        SameDiff existingOwner = owners.get(subOutName);
                        owners.put(sourceName, existingOwner != null ? existingOwner : subFn);
                    }
                    result.add(new ExecutionNode(
                            prefix + "identity$" + subOutName,
                            new Identity(),
                            Collections.singletonList(sourceName),
                            Collections.singletonList(parentOutName),
                            new HashSet<>(),
                            ExecutionNode.ExecutionNodeType.STANDARD_OP,
                            targetFrame));
                }
            } finally {
                namePath.remove(namePath.size() - 1);
                activeStack.remove(subFn);
            }
        }
        return result;
    }

    /**
     * Inline every {@code invoke} node (sub-graph delegation) in {@code executionOrder},
     * recursively, so the native executor never sees an op it has no shape function for.
     * Returns the input list unchanged (and an empty owners map) when there is nothing to
     * inline — the common case pays nothing for this pass.
     */
    private static InlineResult inlineInvokes(List<ExecutionNode> executionOrder) {
        boolean anyInvoke = false;
        for (ExecutionNode node : executionOrder) {
            if (node.getOperation() instanceof Invoke) {
                anyInvoke = true;
                break;
            }
        }
        if (!anyInvoke) {
            return new InlineResult(executionOrder, Collections.emptyMap());
        }

        Map<String, SameDiff> owners = new HashMap<>();
        Set<SameDiff> activeStack = Collections.newSetFromMap(new IdentityHashMap<>());
        List<ExecutionNode> expanded = expandInvokes(executionOrder, activeStack, new ArrayList<>(), owners, new int[1]);
        return new InlineResult(expanded, owners);
    }

    /**
     * Build the native-slot replacement for an {@code ExternalErrorsFunction} node: a plain
     * {@code identity} op reading the externally-supplied gradient placeholder
     * ({@code fn.getGradPlaceholderName()}) and writing the EEF node's own dummy output name.
     * This reproduces exactly what InferenceSession produces for this op today —
     * {@code InferenceSession#doExec} and {@code InferenceSession#executeOperations} both
     * copy that same placeholder's value, unchanged, into the dummy output — using the
     * existing external-input/output machinery (replay, staleness, dtype) instead of a
     * native EEF implementation. EEF never has a real native shape function: the value is
     * injected directly, not computed.
     */
    private static ExecutionNode identitySlotForExternalErrors(ExecutionNode node, ExternalErrorsFunction fn) {
        return new ExecutionNode(
                node.getOperationName(),
                new Identity(),
                Collections.singletonList(fn.getGradPlaceholderName()),
                node.getOutputVariables(),
                new HashSet<>(),
                ExecutionNode.ExecutionNodeType.STANDARD_OP,
                node.getFrameInfo());
    }

    /** Result of {@link #classifyExecutionOrder}: the filtered/converted op list plus whether
     *  any control-flow op is present in it. */
    private static final class ClassifyResult {
        final List<ExecutionNode> opNodes;
        final boolean hasControlFlow;

        ClassifyResult(List<ExecutionNode> opNodes, boolean hasControlFlow) {
            this.opNodes = opNodes;
            this.hasControlFlow = hasControlFlow;
        }
    }

    /**
     * Filter an execution order down to actual ops (dropping VARIABLE_INIT/PLACEHOLDER_SET
     * bookkeeping nodes), detect whether any control-flow op is present, and replace every
     * {@code ExternalErrorsFunction} node with its identity-slot replacement ({@link
     * #identitySlotForExternalErrors}). This is the ONE classification path for both the
     * top-level graph's own execution order ({@link #compile}'s Step 1) and, recursively, each
     * invoked sub-function's own execution order ({@link #expandInvokes}, before it is
     * loop-structured and spliced in) — there is no separate, invoke-specific copy of this
     * logic.
     */
    private static ClassifyResult classifyExecutionOrder(List<ExecutionNode> executionOrder) {
        List<ExecutionNode> opNodes = new ArrayList<>();
        boolean hasControlFlow = false;
        for (ExecutionNode node : executionOrder) {
            if (node.getNodeType() == ExecutionNode.ExecutionNodeType.VARIABLE_INIT ||
                    node.getNodeType() == ExecutionNode.ExecutionNodeType.PLACEHOLDER_SET) {
                continue;
            }
            if (node.getNodeType() == ExecutionNode.ExecutionNodeType.CONTROL_FLOW_OP) {
                hasControlFlow = true;
            }
            DifferentialFunction nodeOp = node.getOperation();
            if (nodeOp != null) {
                String opNameLower = nodeOp.opName().toLowerCase(Locale.ROOT);
                if (opNameLower.equals("switch") || opNameLower.equals("merge") ||
                        opNameLower.equals("enter") || opNameLower.equals("exit") ||
                        opNameLower.equals("next_iteration") || opNameLower.equals("loop_cond")) {
                    hasControlFlow = true;
                }
                // ExternalErrorsFunction never gets a native slot. Compile it as a plain
                // `identity` op instead of bailing to the standard path, keeping its exact
                // operationName so Step 1b's by-name loop-region lookups (if this node happens
                // to sit inside a while body) still resolve it correctly. Tensor array ops
                // (create_list, stack_list, etc.) need no conversion here: they now compile to
                // native list-valued DSP slots (ADR-0152) via the requiresDynamic=true branch
                // in compile()'s Step 4, which applies uniformly to every node in the final
                // opNodes list regardless of whether it came from the top-level graph or was
                // spliced in by invoke inlining.
                if (nodeOp instanceof ExternalErrorsFunction) {
                    opNodes.add(identitySlotForExternalErrors(node, (ExternalErrorsFunction) nodeOp));
                    continue;
                }
            }
            opNodes.add(node);
        }
        return new ClassifyResult(opNodes, hasControlFlow);
    }

    /**
     * Strip every leading {@code "__invoke$<seq>$"} prefix {@link #renameOne} applies when
     * splicing an invoked sub-function's own (never-aliased) names into the parent plan. A
     * nested invoke-of-invoke chain stacks one prefix per nesting level (outermost first), so
     * this strips all of them in one pass. The result is the bare name as actually registered
     * on the OWNING SameDiff instance's own variable map: renaming only ever happens at the
     * compiler/executor bookkeeping layer (owners/externalInputOwners, {@code ExecutionNode}
     * input/output names) — it never touches the sub-function's own {@code SameDiff} variable
     * map, which still only knows the bare, un-prefixed name. {@code owners}/
     * {@code externalInputOwners} never stores an alias-mapped name (those map straight through
     * to a parent-level name and are never put into the owners map — see {@link #renameOne}),
     * only ones that went through this exact prefixing, so stripping is always well-defined for
     * any key actually present as an {@code externalInputOwners} key.
     */
    static String stripInvokePrefix(String name) {
        if (name == null) {
            return null;
        }
        String stripped = name;
        while (stripped.startsWith(INVOKE_PREFIX_MARKER)) {
            int closingDollar = stripped.indexOf('$', INVOKE_PREFIX_MARKER.length());
            if (closingDollar < 0) {
                break;
            }
            stripped = stripped.substring(closingDollar + 1);
        }
        return stripped;
    }

    /**
     * Classify an external input's source type, consulting {@code externalInputOwners}
     * first: a sub-function constant/variable/placeholder spliced in by invoke inlining
     * carries its true type from the instance that actually owns it, which is never
     * discoverable via {@code dag.getConstants()}/{@code getVariables()} — those sets only
     * ever describe the top-level graph the DAG was built from.
     */
    private static byte classifySourceType(String name, String baseName, ForwardExecutionDAG dag,
                                            Map<String, SameDiff> externalInputOwners) {
        SameDiff owner = externalInputOwners.get(name);
        if (owner == null) {
            owner = externalInputOwners.get(baseName);
        }
        if (owner != null) {
            // Look up by the OWNER's own (un-prefixed) name: externalInputOwners is keyed by
            // the fully-prefixed splice-time name, but the owning SameDiff instance's variable
            // map was never renamed, so a direct lookup by the prefixed key always misses and
            // silently falls through to the wrong SOURCE_PLACEHOLDER default below.
            Variable ownerVarMeta = owner.getVariables().get(stripInvokePrefix(name));
            if (ownerVarMeta == null) {
                ownerVarMeta = owner.getVariables().get(stripInvokePrefix(baseName));
            }
            VariableType ownerType = ownerVarMeta != null ? ownerVarMeta.getVariable().getVariableType() : null;
            if (ownerType == VariableType.CONSTANT) {
                return DynamicShapeSlot.SOURCE_CONSTANT;
            } else if (ownerType == VariableType.VARIABLE) {
                return DynamicShapeSlot.SOURCE_VARIABLE;
            }
            return DynamicShapeSlot.SOURCE_PLACEHOLDER;
        }
        if (dag.getConstants().contains(name) || dag.getConstants().contains(baseName)) {
            return DynamicShapeSlot.SOURCE_CONSTANT;
        } else if (dag.getVariables().contains(name) || dag.getVariables().contains(baseName)) {
            return DynamicShapeSlot.SOURCE_VARIABLE;
        }
        return DynamicShapeSlot.SOURCE_PLACEHOLDER;
    }

    /**
     * Compile a DynamicShapePlan from a ForwardExecutionDAG.
     *
     * @param sd             the SameDiff graph
     * @param dag            the forward execution DAG
     * @param requestedOutputs the output variable names
     * @return a compiled DynamicShapePlan, or null if control flow ops are detected
     */
    public static DynamicShapePlan compile(SameDiff sd, ForwardExecutionDAG dag,
                                            Set<String> requestedOutputs) {
        // Use getExecutionOrder() (not getFrameAwareExecutionOrder()) to preserve
        // correct topological ordering for control flow ops. Frame-aware ordering
        // groups Enter ops into child frames, placing them after their Merge consumers.
        List<ExecutionNode> executionOrder = dag.getExecutionOrder();

        // Step 1: Filter to actual ops, classify control flow ops. ExternalErrorsFunction is
        // scanned DAG-locally (not across the full SameDiff op map): an EEF node that is not
        // actually reachable from requestedOutputs is irrelevant to this plan — e.g. the
        // backward chain seeded by SameDiffUtils.externalErrors() typically never needs the
        // EEF node's own dummy forward output, only the gradient placeholder it creates.
        //
        // invoke nodes pass through unchanged here, inlined only in Step 1c below, AFTER
        // loop structuring: detectWhileLoopRegions()/loopStructuredOrder() (Step 1b) look
        // nodes up by name against the original, un-inlined `dag`, so an invoke sitting
        // inside a while body must still be present (and named exactly as `dag` recorded it)
        // when that pass runs, or it silently falls out of the loop's region and gets placed
        // after the whole loop block instead of inside it. Splicing invoke's expansion in
        // place AFTERWARDS, once the invoke node's position inside (or outside) any loop
        // block is already fixed, cannot displace it relative to that block.
        // Tensor array ops (create_list, stack_list, etc.) now compile to native list-valued
        // DSP slots (ADR-0152): NativeDynamicShapePlan.h's listSlots_ side-table plus
        // NativeSlot::isListOp()/executeListSlot(). No bail here; the requiresDynamic=true
        // branch in Step 4 below (BaseTensorOp) still applies, since a list op's dense outputs
        // (read_list/gather_list/stack_list/pick_list/size_list) depend on the list's runtime
        // contents, not on any input's static shape. ExternalErrorsFunction never gets a
        // native slot; classifyExecutionOrder compiles it as a plain `identity` op instead of
        // bailing to the standard path, keeping its exact operationName so Step 1b's by-name
        // loop-region lookups (if this node happens to sit inside a while body) still resolve
        // it correctly. This classification is also reused, recursively, for each invoked
        // sub-function's own execution order (see expandInvokes) — one code path, not a
        // parallel invoke-specific copy.
        ClassifyResult step1 = classifyExecutionOrder(executionOrder);
        List<ExecutionNode> opNodes = step1.opNodes;
        boolean hasControlFlow = step1.hasControlFlow;

        // Step 1b: lay every while loop out as one block, nested loops inside their parent's
        // block. The native executor restarts a loop from its first Merge once its last
        // NextIteration has run, so the block must hold the whole loop and nothing else.
        if (hasControlFlow) {
            opNodes = InferenceSession.loopStructuredOrder(dag, opNodes);
        }

        // Step 1c: inline every `invoke` node in place, recursively (nested invoke flattens
        // bottom-up; a cyclic chain throws rather than silently falling back — see
        // expandInvokes). Run only now, after loop structuring has fixed each invoke node's
        // position relative to any enclosing while loop's Merge/NextIteration/Exit, so
        // splicing its expansion in at that exact list position cannot move it out of the
        // loop's block.
        InlineResult inlineResult = inlineInvokes(opNodes);
        opNodes = inlineResult.executionOrder;
        Map<String, SameDiff> externalInputOwners = inlineResult.externalInputOwners;
        // An invoked sub-function's own while loop (if it has one) was already structured
        // against ITS OWN execution DAG and renamed before being spliced in above (see
        // expandInvokes) -- so by this point every spliced control-flow node is already
        // correctly block-positioned; there is nothing left to re-run Step 1b against here.
        // hasControlFlow itself, though, still needs updating: Step 1's scan ran before any
        // spliced node existed, and the loop-region/if-frame-gating passes further below (Step
        // 6c) gate solely on this flag, not on any node's own nodeType.
        if (!hasControlFlow) {
            for (ExecutionNode node : opNodes) {
                if (node.getNodeType() == ExecutionNode.ExecutionNodeType.CONTROL_FLOW_OP) {
                    hasControlFlow = true;
                    break;
                }
            }
        }

        // Step 1d: external-input-as-output passthrough. A requested output can legitimately be
        // a bare external input (placeholder/variable/constant) with no producing op at all --
        // e.g. GradCheckUtil requesting a gradient variable name that coincides with the forward
        // graph's own placeholder/variable name in the grad function's SameDiff. This used to
        // fall all the way back to the standard path (Step 8, below, used to return null here).
        // Instead synthesize one `identity` op per such requested output, reading the external
        // name and producing a fresh internal name -- the same mechanism
        // identitySlotForExternalErrors already uses for EEF's dummy output, needed here for the
        // same reason: an op's own input and its own output can never be the same name (Step 5's
        // self-reference check would reject it as a self-loop) even though the two conceptually
        // name the "same" value end to end. externalOutputPassthroughNames lets Step 8 resolve
        // the original requested name to this synthetic slot.
        Set<String> alreadyProducedNames = new HashSet<>();
        for (ExecutionNode node : opNodes) {
            alreadyProducedNames.addAll(node.getOutputVariables());
        }
        Map<String, String> externalOutputPassthroughNames = new HashMap<>();
        int passthroughSeq = 0;
        for (String outputName : requestedOutputs) {
            if (alreadyProducedNames.contains(outputName)) {
                continue;
            }
            boolean isExternal = dag.getConstants().contains(outputName)
                    || dag.getVariables().contains(outputName)
                    || dag.getRequiredPlaceholders().contains(outputName);
            if (!isExternal) {
                continue;
            }
            String syntheticOutputName = "__dsp_output_passthrough$" + (passthroughSeq++) + "$" + outputName;
            opNodes.add(new ExecutionNode(
                    "__dsp_output_passthrough$" + outputName,
                    new Identity(),
                    Collections.singletonList(outputName),
                    Collections.singletonList(syntheticOutputName),
                    new HashSet<>(),
                    ExecutionNode.ExecutionNodeType.STANDARD_OP,
                    FrameInfo.OUTER_FRAME));
            externalOutputPassthroughNames.put(outputName, syntheticOutputName);
            log.debug("DSP compile: requested output '{}' is a bare external input with no " +
                    "producing op -- synthesized an identity passthrough slot ('{}') instead of " +
                    "falling back to the standard path.", outputName, syntheticOutputName);
        }

        // Step 1e: Capturability-aware topological coalescing (non-control-flow DAGs).
        // Arbitrary serialized/DFS topological orders can interleave independent capturable ops
        // (e.g. 64 scatter_nd_update / expand_dims) with non-capturable ops (e.g. 64 tensor-input
        // strided_slice), fragmenting a graph into 135+ tiny segments with 64 separate CUDA graph
        // captures and 64 host-blocking GPU syncs. Two-wave hysteresis Kahn scheduling drains all
        // ready capturable ops before switching to non-capturable ops (and vice versa), preserving
        // every data (RAW), control (dependsOnOperations), and stateful/in-place (WAR/WAW/RAW)
        // dependency while minimizing capturable<->non-capturable segment boundaries.
        if (!hasControlFlow && opNodes.size() >= 4) {
            opNodes = coalesceCapturableSchedule(opNodes);
        }

        // Step 2: Build external input index maps
        // External inputs = constants + variables + placeholders
        // They are referenced by negative indices: -(externalIndex + 1)
        List<String> externalInputKeys = new ArrayList<>();
        List<Byte> externalInputSourceTypes = new ArrayList<>();
        Map<String, Integer> externalIndexMap = new HashMap<>();

        for (String constName : dag.getConstants()) {
            int idx = externalInputKeys.size();
            externalInputKeys.add(constName);
            externalInputSourceTypes.add(DynamicShapeSlot.SOURCE_CONSTANT);
            externalIndexMap.put(constName, idx);
        }
        for (String varName : dag.getVariables()) {
            if (!externalIndexMap.containsKey(varName)) {
                int idx = externalInputKeys.size();
                externalInputKeys.add(varName);
                externalInputSourceTypes.add(DynamicShapeSlot.SOURCE_VARIABLE);
                externalIndexMap.put(varName, idx);
            }
        }
        for (String phName : dag.getRequiredPlaceholders()) {
            if (!externalIndexMap.containsKey(phName)) {
                int idx = externalInputKeys.size();
                externalInputKeys.add(phName);
                externalInputSourceTypes.add(DynamicShapeSlot.SOURCE_PLACEHOLDER);
                externalIndexMap.put(phName, idx);
            }
        }

        // Step 3: Assign sequential flat output slot indices per op output variable.
        // Two different ops MUST NOT produce the same output variable name — that
        // would alias their output slots and let one op's buffer be read as another's
        // (e.g. a [512,2] scatter_nd_update buffer flattened into a gather indices
        // input, producing OOB index errors). Detect collisions explicitly and bail
        // to the standard path rather than compiling a silently-aliased plan.
        Map<String, Integer> varToOutputSlot = new HashMap<>();
        // Reverse map only used when a collision fires, to identify the prior producer.
        Map<Integer, String> slotToProducerOp = new HashMap<>();
        int nextSlotIndex = 0;

        for (int producerStep = 0; producerStep < opNodes.size(); producerStep++) {
            ExecutionNode node = opNodes.get(producerStep);
            String producerOpName = node.getOperationName();
            for (String outputVar : node.getOutputVariables()) {
                Integer prevSlot = varToOutputSlot.put(outputVar, nextSlotIndex);
                if (prevSlot != null) {
                    // A genuine graph-construction bug, not an unsupported-but-valid shape: two
                    // different ExecutionNodes claiming the same output variable name means the
                    // plan would silently alias their slots (one op's buffer read as another's,
                    // e.g. a [512,2] scatter_nd_update buffer flattened into a gather indices
                    // input -> OOB index errors). SameDiff's variable model is 1:1 (name ->
                    // Variable); this never fires for a legitimate in-place op, which still gets
                    // its own distinct output variable name even when its underlying NDArray
                    // buffer is aliased to an input's. Silently falling back to the standard
                    // path would let this bug through undiagnosed, so it throws instead.
                    String prevOp = slotToProducerOp.get(prevSlot);
                    String message = "DSP compile: output variable name collision — '" + outputVar
                            + "' was already assigned to slot " + prevSlot + " by op '" + prevOp
                            + "', now reassigned to slot " + nextSlotIndex + " by op '" + producerOpName
                            + "' at step " + producerStep + ". Plan would silently alias slots.";
                    log.error(message);
                    throw new IllegalStateException(message);
                }
                slotToProducerOp.put(nextSlotIndex, producerOpName);
                nextSlotIndex++;
            }
        }
        int totalOutputSlots = nextSlotIndex;

        // Step 4: Build DynamicShapeSlots with input wiring
        DynamicShapeSlot[] slots = new DynamicShapeSlot[opNodes.size()];
        // Track which step each output slot is produced at (for liveness)
        int[] slotProducerStep = new int[totalOutputSlots];
        Arrays.fill(slotProducerStep, -1);
        // Track last consumer step for each output slot
        int[] slotLastConsumerStep = new int[totalOutputSlots];
        Arrays.fill(slotLastConsumerStep, -1);

        for (int stepIdx = 0; stepIdx < opNodes.size(); stepIdx++) {
            ExecutionNode node = opNodes.get(stepIdx);
            // Use the node's own operation reference (see the Step 1 loop above for why
            // sd.getOps() lookup-by-name cannot be used here: inlined/synthesized nodes are
            // never registered in sd's op map).
            DifferentialFunction op = node.getOperation();
            if (op == null) {
                // Reachable: classifyExecutionOrder (Step 1) explicitly null-checks
                // node.getOperation() before its own switch/merge/EEF classification and still
                // passes a null-operation node through unchanged otherwise, so one can arrive
                // here. A null operation on a STANDARD_OP/CONTROL_FLOW_OP node (anything that
                // reached this far — VARIABLE_INIT/PLACEHOLDER_SET nodes are filtered out before
                // Step 1 ever returns) means ForwardExecutionDAGBuilder resolved an op name to a
                // SameDiffOp whose own DifferentialFunction reference was never populated — a
                // graph-construction bug upstream of this compiler, not an unsupported-but-valid
                // shape. Silently falling back would hide that bug.
                String message = "DSP compile: node '" + node.getOperationName()
                        + "' has a null operation reference at step " + stepIdx + ".";
                log.error(message);
                throw new IllegalStateException(message);
            }
            String opName = op.opName();
            if (opName == null) {
                opName = "unknown";
            }
            String opNameLower = opName.toLowerCase(Locale.ROOT);

            boolean isCustomOp = op instanceof CustomOp;

            // Detect legacy op type and opNum for ops not registered as
            // DeclarableOp in C++ (legacy transform, scalar, pairwise ops).
            // These will be constructed as LegacyOp wrappers in C++.
            int legacyOpType = DynamicShapeSlot.LEGACY_NONE;
            int legacyOpNum = -1;
            if (!isCustomOp) {
                if (op instanceof BaseTransformStrictOp) {
                    legacyOpType = DynamicShapeSlot.LEGACY_TRANSFORM_STRICT;
                    legacyOpNum = ((BaseTransformStrictOp) op).opNum();
                } else if (op instanceof BaseTransformSameOp) {
                    // BaseTransformSameOp with 2 array inputs (e.g. CompareAndReplace, which
                    // extends BaseTransformSameOp but has both x and y) must use the pairwise
                    // execution path (execPairwiseTransform). With a single input it is a
                    // standard single-input transform (execTransformSame).
                    // NativeOpExecutioner makes this same distinction via op.y() != null.
                    if (node.getInputVariables().size() >= 2) {
                        legacyOpType = DynamicShapeSlot.LEGACY_PAIRWISE_TRANSFORM;
                    } else {
                        legacyOpType = DynamicShapeSlot.LEGACY_TRANSFORM_SAME;
                    }
                    legacyOpNum = ((BaseTransformSameOp) op).opNum();
                } else if (op instanceof BaseTransformFloatOp) {
                    legacyOpType = DynamicShapeSlot.LEGACY_TRANSFORM_FLOAT;
                    legacyOpNum = ((BaseTransformFloatOp) op).opNum();
                } else if (op instanceof BaseTransformAnyOp) {
                    // Two-input TRANSFORM_ANY ops (RemainderOp) execute as pairwise transforms,
                    // matching NativePlanCompiler's legacyOpTypeForFlatOp and the executioners'
                    // y != null dispatch; single-input ones run execTransformAny.
                    if (node.getInputVariables().size() >= 2) {
                        legacyOpType = DynamicShapeSlot.LEGACY_PAIRWISE_TRANSFORM;
                    } else {
                        legacyOpType = DynamicShapeSlot.LEGACY_TRANSFORM_ANY;
                    }
                    legacyOpNum = ((BaseTransformAnyOp) op).opNum();
                } else if (op instanceof BaseTransformBoolOp &&((BaseTransformBoolOp) op).opType() == Op.Type.PAIRWISE_BOOL) {
                    legacyOpType = DynamicShapeSlot.LEGACY_PAIRWISE_BOOL;
                    legacyOpNum = ((BaseTransformBoolOp) op).opNum();
                } else if (op instanceof BaseTransformBoolOp) {
                    legacyOpType = DynamicShapeSlot.LEGACY_TRANSFORM_BOOL;
                    legacyOpNum = ((BaseTransformBoolOp) op).opNum();
                } else if (op instanceof BaseScalarBoolOp) {
                    legacyOpType = DynamicShapeSlot.LEGACY_SCALAR_BOOL;
                    legacyOpNum = ((BaseScalarBoolOp) op).opNum();
                } else if (op instanceof BaseScalarOp) {
                    legacyOpType = DynamicShapeSlot.LEGACY_SCALAR;
                    legacyOpNum = ((BaseScalarOp) op).opNum();
                } else if (op instanceof BaseReduce3Op) {
                    // Must precede BaseReduceFloatOp — BaseReduce3Op extends BaseReduceFloatOp.
                    legacyOpType = DynamicShapeSlot.LEGACY_REDUCE_3;
                    legacyOpNum = ((BaseReduce3Op) op).opNum();
                } else if (op instanceof BaseReduceFloatOp) {
                    legacyOpType = DynamicShapeSlot.LEGACY_REDUCE_FLOAT;
                    legacyOpNum = ((BaseReduceFloatOp) op).opNum();
                } else if (op instanceof BaseReduceSameOp) {
                    legacyOpType = DynamicShapeSlot.LEGACY_REDUCE_SAME;
                    legacyOpNum = ((BaseReduceSameOp) op).opNum();
                } else if (op instanceof BaseReduceBoolOp) {
                    legacyOpType = DynamicShapeSlot.LEGACY_REDUCE_BOOL;
                    legacyOpNum = ((BaseReduceBoolOp) op).opNum();
                } else if (op instanceof BaseReduceLongOp) {
                    legacyOpType = DynamicShapeSlot.LEGACY_REDUCE_LONG;
                    legacyOpNum = ((BaseReduceLongOp) op).opNum();
                } else if (op instanceof Variance) {
                    // Variance (and subclass StandardDeviation) extend BaseReduceOp directly,
                    // bypassing the typed BaseReduce{Float,Same,Bool,Long} branches.
                    legacyOpType = DynamicShapeSlot.LEGACY_STATS;
                    legacyOpNum = ((Variance) op).opNum();
                } else if (op instanceof BaseIndexAccumulation) {
                    legacyOpType = DynamicShapeSlot.LEGACY_INDEX_REDUCE;
                    legacyOpNum = ((BaseIndexAccumulation) op).opNum();
                } else if (op instanceof BaseBroadcastBoolOp) {
                    // Must precede BaseBroadcastOp in case of any hierarchy overlap.
                    legacyOpType = DynamicShapeSlot.LEGACY_BROADCAST_BOOL;
                    legacyOpNum = ((BaseBroadcastBoolOp) op).opNum();
                } else if (op instanceof BaseBroadcastOp) {
                    legacyOpType = DynamicShapeSlot.LEGACY_BROADCAST;
                    legacyOpNum = ((BaseBroadcastOp) op).opNum();
                } else if (op instanceof BaseRandomOp) {
                    legacyOpType = DynamicShapeSlot.LEGACY_RANDOM;
                    legacyOpNum = ((BaseRandomOp) op).opNum();
                }
            }

            // Detect control flow type
            byte controlFlowType = DynamicShapeSlot.CF_NONE;
            if (node.getNodeType() == ExecutionNode.ExecutionNodeType.CONTROL_FLOW_OP ||
                    hasControlFlow) {
                switch (opNameLower) {
                    case "switch":         controlFlowType = DynamicShapeSlot.CF_SWITCH; break;
                    case "merge":          controlFlowType = DynamicShapeSlot.CF_MERGE; break;
                    case "enter":          controlFlowType = DynamicShapeSlot.CF_ENTER; break;
                    case "exit":           controlFlowType = DynamicShapeSlot.CF_EXIT; break;
                    case "next_iteration": controlFlowType = DynamicShapeSlot.CF_NEXT_ITERATION; break;
                    case "loop_cond":      controlFlowType = DynamicShapeSlot.CF_LOOP_COND; break;
                    default: break; // regular op in a graph with CF ops
                }
            }

            // Build input wiring
            List<String> inputVars = node.getInputVariables();
            int numInputs = inputVars.size();
            int[] inputSourceIndices = new int[numInputs];
            byte[] inputSourceTypes = new byte[numInputs];
            String[] inputVarNames = new String[numInputs];

            boolean hasIntLongInputs = false;

            for (int i = 0; i < numInputs; i++) {
                String inputVar = inputVars.get(i);
                inputVarNames[i] = inputVar;

                Integer outputSlot = varToOutputSlot.get(inputVar);
                if (outputSlot != null) {
                    // Guard against self-reference: an op cannot use its own output as input.
                    // This would create a circular dependency (slot N reads from outputSlot[N]).
                    // Check if outputSlot belongs to this step's op outputs.
                    boolean isSelfRef = false;
                    List<String> myOutputs = node.getOutputVariables();
                    for (String myOut : myOutputs) {
                        Integer mySlot = varToOutputSlot.get(myOut);
                        if (mySlot != null && mySlot.equals(outputSlot)) {
                            isSelfRef = true;
                            break;
                        }
                    }
                    if (isSelfRef) {
                        // A genuine graph-construction bug (a true cycle: op reads its own
                        // output), not an unsupported-but-valid shape. SameDiff's graph-level
                        // variable naming never aliases an op's own output name onto one of its
                        // own input names for a legitimate in-place op -- the underlying NDArray
                        // buffer can be aliased, but the SDVariable name is still distinct, so
                        // this never fires for one. Silently falling back would let the bug
                        // through undiagnosed.
                        String message = "DSP compile: self-reference detected at step " + stepIdx
                                + " (op '" + opName + "'): input '" + inputVar
                                + "' resolves to its own output slot " + outputSlot + ".";
                        log.error(message);
                        throw new IllegalStateException(message);
                    }
                    // This input comes from another op's output
                    inputSourceIndices[i] = outputSlot;
                    inputSourceTypes[i] = DynamicShapeSlot.SOURCE_OP_OUTPUT;
                    // Update last consumer
                    if (stepIdx > slotLastConsumerStep[outputSlot]) {
                        slotLastConsumerStep[outputSlot] = stepIdx;
                    }
                } else {
                    // External input
                    Integer externalIdx = externalIndexMap.get(inputVar);
                    if (externalIdx == null) {
                        // Variable not in any map - might be from a suffix pattern
                        // Try stripping output index suffix (e.g., "op_name:1" -> "op_name")
                        String baseName = inputVar.contains(":") ?
                                inputVar.substring(0, inputVar.lastIndexOf(':')) : inputVar;
                        externalIdx = externalIndexMap.get(baseName);
                        outputSlot = varToOutputSlot.get(baseName);
                        if (outputSlot != null) {
                            // Self-reference guard for baseName fallback
                            boolean isSelfRef2 = false;
                            List<String> myOutputs2 = node.getOutputVariables();
                            for (String myOut : myOutputs2) {
                                Integer mySlot = varToOutputSlot.get(myOut);
                                if (mySlot != null && mySlot.equals(outputSlot)) {
                                    isSelfRef2 = true;
                                    break;
                                }
                            }
                            if (isSelfRef2) {
                                // Same genuine graph-construction bug as the direct-name
                                // self-reference check above, just reached via the ":"-suffix
                                // baseName fallback; see that check's comment for why this never
                                // fires for a legitimate in-place op.
                                String message = "DSP compile: self-reference detected at step " + stepIdx
                                        + " (op '" + opName + "'): input '" + inputVar + "' (baseName '"
                                        + baseName + "') resolves to its own output slot " + outputSlot + ".";
                                log.error(message);
                                throw new IllegalStateException(message);
                            }
                            inputSourceIndices[i] = outputSlot;
                            inputSourceTypes[i] = DynamicShapeSlot.SOURCE_OP_OUTPUT;
                            if (stepIdx > slotLastConsumerStep[outputSlot]) {
                                slotLastConsumerStep[outputSlot] = stepIdx;
                            }
                            continue;
                        }
                    }
                    if (externalIdx == null) {
                        // Last resort: add it as external.
                        // Log a warning — this variable's producing op was expected to be
                        // in the plan's execution subgraph, but it wasn't found in
                        // varToOutputSlot. For VariableType.ARRAY variables, this means
                        // ext input resolution will fall back to sd.getVariable().getArr()
                        // which may return a stale/zero-initialized value.
                        SameDiff varMetaOwner = externalInputOwners.containsKey(inputVar) ?
                                externalInputOwners.get(inputVar) : sd;
                        Variable varMeta = varMetaOwner.getVariables().get(inputVar);
                        VariableType vType = varMeta != null ? varMeta.getVariable().getVariableType() : null;
                        String outputOfOp = varMeta != null ? varMeta.getOutputOfOp() : null;
                        if (vType == VariableType.ARRAY || (outputOfOp != null && !outputOfOp.isEmpty())) {
                            if (hasControlFlow) {
                                // In a control-flow graph, an op-produced variable falling
                                // outside the executable subgraph means the frame split is
                                // structurally incomplete (e.g. ifCond Switch-frame *_flatN
                                // artifacts) — the native executor would demand an external
                                // no one can supply. Per this method's contract, signal the
                                // standard interpreted path (which fully supports
                                // Switch/Merge) instead of emitting a broken plan.
                                log.warn("DSP compile: op-produced variable '{}' (op '{}') has no " +
                                        "slot in a control-flow graph — plan would be structurally " +
                                        "incomplete. Falling back to the standard execution path.",
                                        inputVar, outputOfOp);
                                return null;
                            }
                            log.warn("DSP compile: {} variable '{}' (produced by op '{}') at step {} " +
                                    "(op '{}') input[{}] has no output slot and is not in external maps. " +
                                    "Adding as last-resort external input ext[{}]. This will resolve " +
                                    "via getArr() which may be stale/zero on first execution.",
                                    vType, inputVar, outputOfOp, stepIdx, opName, i, externalInputKeys.size());
                        }
                        externalIdx = externalInputKeys.size();
                        externalInputKeys.add(inputVar);
                        // externalInputSourceTypes is PARALLEL to externalInputKeys —
                        // every other add site pairs them; this last-resort path didn't,
                        // desyncing the lists (IndexOutOfBounds in the ext-input
                        // diagnostics/frozen-tracking loops once any last-resort
                        // external exists, e.g. control-flow/ifCond graphs).
                        String lastResortBase = inputVar.contains(":") ?
                                inputVar.substring(0, inputVar.lastIndexOf(':')) : inputVar;
                        externalInputSourceTypes.add(
                                classifySourceType(inputVar, lastResortBase, dag, externalInputOwners));
                        externalIndexMap.put(inputVar, externalIdx);
                    }
                    inputSourceIndices[i] = -(externalIdx + 1);

                    // Determine source type — check both inputVar and baseName
                    // (inputVar may have ":0" suffix that constants/variables don't)
                    String baseName2 = inputVar.contains(":") ?
                            inputVar.substring(0, inputVar.lastIndexOf(':')) : inputVar;
                    inputSourceTypes[i] = classifySourceType(inputVar, baseName2, dag, externalInputOwners);
                }

                // Check for INT/LONG inputs (for sync flag)
                // Also check for string-type inputs (UTF8/UTF16/UTF32): the native executor
                // calls buffer() on all external inputs, which calls BUILD_SINGLE_SELECTOR
                // with SD_COMMON_TYPES_ALL — string types are excluded from that macro and
                // will throw "Unexpected error with data type UTF8". Fall back to standard
                // execution so the string constants pass through the Java-side op as-is.
                SameDiff sdVarOwner = externalInputOwners.containsKey(inputVar) ?
                        externalInputOwners.get(inputVar) : sd;
                SDVariable sdVar = sdVarOwner.getVariable(inputVar);
                if (sdVar != null) {
                    DataType dt = sdVar.dataType();
                    if (dt == DataType.INT || dt == DataType.LONG) {
                        hasIntLongInputs = true;
                    }
                    if (dt == DataType.UTF8 || dt == DataType.UTF16 || dt == DataType.UTF32) {
                        boolean shapeMetadataOnlyOp = "rank".equals(opNameLower)
                                || "size".equals(opNameLower)
                                || "size_at".equals(opNameLower)
                                || "shape_of".equals(opNameLower);
                        if (!shapeMetadataOnlyOp) {
                            log.debug("DSP compile: op '{}' at step {} has string-type input '{}' ({}). " +
                                    "Native executor cannot handle string buffers. Falling back to standard path.",
                                    opName, stepIdx, inputVar, dt);
                            return null;
                        }
                    }
                }
            }

            // Diagnostic: trace gather op wiring so we can identify the producer
            // variable when slot-1268-style OOB index errors fire at runtime.
            if ("gather".equals(opNameLower)) {
                // Resolve the first output's slot index so we can correlate this
                // log line with the C++ slot index that fires errors.
                int firstOutSlot = -1;
                List<String> myOuts = node.getOutputVariables();
                if (!myOuts.isEmpty()) {
                    Integer s = varToOutputSlot.get(myOuts.get(0));
                    if (s != null) firstOutSlot = s;
                }
                StringBuilder sb = new StringBuilder();
                sb.append("DSP_GATHER_COMPILE step=").append(stepIdx);
                sb.append(" outSlot=").append(firstOutSlot);
                sb.append(" op=").append(opName);
                for (int i = 0; i < numInputs; i++) {
                    int srcIdx = inputSourceIndices[i];
                    String srcDesc;
                    if (srcIdx >= 0) {
                        srcDesc = "OP_OUTPUT[slot=" + srcIdx + "]";
                    } else {
                        int extIdx = -(srcIdx + 1);
                        String extKey = extIdx < externalInputKeys.size() ?
                                externalInputKeys.get(extIdx) : "?";
                        byte t = inputSourceTypes[i];
                        String typeStr = t == DynamicShapeSlot.SOURCE_CONSTANT ? "CONSTANT" :
                                t == DynamicShapeSlot.SOURCE_VARIABLE ? "VARIABLE" :
                                t == DynamicShapeSlot.SOURCE_PLACEHOLDER ? "PLACEHOLDER" : "?";
                        srcDesc = typeStr + "[ext=" + extIdx + ",name=" + extKey + "]";
                    }
                    sb.append(" in[").append(i).append("]=")
                            .append(inputVarNames[i]).append("→").append(srcDesc);
                }
                log.info(sb.toString());
            }

            // Build output wiring
            List<String> outputVars = node.getOutputVariables();
            int numOutputs = outputVars.size();
            int[] outputSlotIndices = new int[numOutputs];
            String[] outputVarNames = new String[numOutputs];
            for (int i = 0; i < numOutputs; i++) {
                String outputVar = outputVars.get(i);
                outputVarNames[i] = outputVar;
                Integer slot = varToOutputSlot.get(outputVar);
                outputSlotIndices[i] = slot != null ? slot : -1;
                if (slot != null) {
                    slotProducerStep[slot] = stepIdx;
                }
            }

            // Determine if this op needs dynamic shape inference (computed here, ahead of the
            // zero-input static-shape attempt below, specifically so that attempt can be skipped
            // for ops whose output shape is never static in the first place — e.g. TensorArray
            // itself, a zero-input BaseTensorOp that allocates an empty, dynamically-growing list
            // handle. Those ops compile to native list-valued DSP slots (ADR-0152) via this same
            // requiresDynamic=true flag, consumed by NativeDynamicShapePlan.h's listSlots_ side
            // table / NativeSlot::isListOp()/executeListSlot() — calculateOutputShape() on them
            // either throws or returns incomplete info by design, so treating that as "unsupported
            // graph" and bailing to the standard path was wrong; it is simply "no static shape to
            // report, shape is resolved dynamically instead".
            boolean requiresDynamic = false;
            if (op instanceof BaseTensorOp) {
                requiresDynamic = true;
            }

            // Zero-input ops have no runtime tensor shape for native shape inference.
            // Preserve the shape infos already declared by the op instead of inventing
            // a synthetic input or encoding shape metadata as execution arguments. Skip this
            // entirely for ops already known to require dynamic shape inference (see above) —
            // there is no static shape to collect for them, by design, not by failure.
            long[][] staticOutputShapeInfos = new long[0][];
            if (numInputs == 0 && numOutputs > 0 && !requiresDynamic) {
                try {
                    staticOutputShapeInfos = copyStaticOutputShapeInfos(op, numOutputs);
                } catch (RuntimeException e) {
                    log.debug("DSP compile: zero-input op '{}' did not provide static output shapes. " +
                            "Falling back to standard path.", opName, e);
                    return null;
                }
                if (staticOutputShapeInfos == null) {
                    log.debug("DSP compile: zero-input op '{}' returned incomplete static output shapes. " +
                            "Falling back to standard path.", opName);
                    return null;
                }
            }

            // Freeze op arguments
            long[] iArgs = new long[0];
            long[] sourceIArgs = null;
            double[] tArgs = new double[0];
            boolean[] bArgs = new boolean[0];
            DataType[] dArgs = new DataType[0];
            String[] sArgs = new String[0];
            if (isCustomOp && op instanceof DynamicCustomOp) {
                DynamicCustomOp dynOp = (DynamicCustomOp) op;
                // Guard against ops (e.g. BatchMmulBp) that return null from arg accessors
                // when their argument lists are null instead of empty.
                long[] rawIArgs = dynOp.iArgs();
                sourceIArgs = rawIArgs == null ? new long[0] : rawIArgs.clone();
                double[] rawTArgs = dynOp.tArgs();
                boolean[] rawBArgs = dynOp.bArgs();
                DataType[] rawDArgs = dynOp.dArgs();
                String[] rawSArgs = dynOp.sArgs();
                iArgs = rawIArgs != null ? rawIArgs : new long[0];
                tArgs = rawTArgs != null ? rawTArgs : new double[0];
                bArgs = rawBArgs != null ? rawBArgs : new boolean[0];
                dArgs = rawDArgs != null ? rawDArgs : new DataType[0];
                sArgs = rawSArgs != null ? rawSArgs : new String[0];

                // strided_slice: iArgs are [beginMask, ellipsisMask, endMask, newAxisMask, shrinkAxisMask].
                // When begin/end/strides come as input tensors (numInputs > 1), the Java op may also
                // store them in iArgs[5+]. The C++ op checks iArgs.size() > 5 to decide between
                // static path (read from iArgs) vs dynamic path (read from input tensors).
                // If we pass all iArgs, the C++ op takes the static path with potentially stale values.
                // Cap to 5 mask values so the C++ op correctly reads from input tensors.
                if ("strided_slice".equals(opNameLower) && iArgs.length > 5 && numInputs > 1) {
                    iArgs = Arrays.copyOf(iArgs, 5);
                }
            } else if (op instanceof BaseScalarOp) {
                // Scalar ops store their scalar value separately (not as tArgs).
                // LegacyScalarOp reads it as tArg[0] and the functor's extraParams as
                // tArgs[1..] (the eager route's extraArgsDataBuff), e.g. ScalarCompareAndSet's
                // {compare, _, eps, mode}.
                BaseScalarOp scalarOp = (BaseScalarOp) op;
                if (scalarOp.scalar() != null) {
                    tArgs = scalarThenFunctorParams(scalarOp.scalar().getDouble(0), scalarOp);
                }
            } else if (op instanceof BaseScalarBoolOp) {
                // Scalar bool ops (gt, lt, eq, etc.) also store scalar separately.
                // BaseScalarBoolOp extends BaseOp (NOT BaseScalarOp), so needs its own branch.
                // LegacyScalarBoolOp reads extraParams as tArgs[1..] (ScalarMatchCondition's eps/mode).
                BaseScalarBoolOp scalarBoolOp = (BaseScalarBoolOp) op;
                if (scalarBoolOp.scalar() != null) {
                    tArgs = scalarThenFunctorParams(scalarBoolOp.scalar().getDouble(0), scalarBoolOp);
                }
            }

            // Legacy transform ops (BaseTransformSameOp, BaseTransformStrictOp,
            // BaseTransformBoolOp, BaseTransformFloatOp, BaseBroadcastOp, BaseBroadcastBoolOp)
            // may store runtime parameters in extraArgs rather than tArgs.
            // For example, CompareAndSet stores [compare, set, eps, mode] in extraArgs.
            // The C++ LegacyTransformSameOp::validateAndExecute builds ExtraArguments from
            // block.getTArguments() — if tArgs is empty, argumentsAsT() returns nullptr,
            // causing SIGSEGV in op_logic(double, double*).
            // Mirror extraArgs → tArgs so the C++ ExtraArguments is populated.
            if (!isCustomOp && tArgs.length == 0 && op instanceof Op) {
                Object[] extras = ((Op) op).extraArgs();
                if (extras != null && extras.length > 0) {
                    double[] packedT = new double[extras.length];
                    for (int i = 0; i < extras.length; i++) {
                        packedT[i] = (extras[i] instanceof Number)
                            ? ((Number) extras[i]).doubleValue()
                            : 0.0;
                    }
                    tArgs = packedT;
                }
            }

            // Reduce ops store dimensions and keepDims separately from iArgs/bArgs.
            // The C++ custom op equivalents (e.g., reduce_sum) expect dimensions as
            // iArgs and keepDims as bArgs[0].
            if (op instanceof BaseReduceOp) {
                BaseReduceOp reduceOp = (BaseReduceOp) op;
                long[] dims = reduceOp.dimensionsArr();
                // If dimensions array is empty, try to get from dimensionz INDArray
                if (dims == null || dims.length == 0) {
                    INDArray dimensionz = reduceOp.dimensions();
                    if (dimensionz != null && !dimensionz.isEmpty()) {
                        dims = dimensionz.toLongVector();
                        // Also update the op's dimensions array so shape inference works correctly
                        reduceOp.setDimensions(dims);
                    }
                }
                if (dims != null && dims.length > 0) {
                    iArgs = dims;
                }
                bArgs = new boolean[]{reduceOp.isKeepDims()};

                // MatchCondition (BaseReduceLongOp) and other reduce ops that carry
                // numeric extraArgs (e.g., compare/eps/mode for condition reductions) need
                // those mirrored into tArgs so LegacyReduceLongOp::validateAndExecute can
                // pass them to the kernel via ExtraArguments.argumentsAsT(x->dataType()).
                Object[] extras = reduceOp.extraArgs();
                if (extras != null && extras.length > 0 && tArgs.length == 0) {
                    double[] packedT = new double[extras.length];
                    for (int i = 0; i < extras.length; i++) {
                        packedT[i] = (extras[i] instanceof Number)
                            ? ((Number) extras[i]).doubleValue()
                            : 0.0;
                    }
                    tArgs = packedT;
                }

                // LegacyStatsOp (Variance/StandardDeviation) expects iArgs[0] = biasCorrected,
                // iArgs[1..] = dimensions. This differs from other reduce ops which put dims at iArgs[0..].
                if (op instanceof Variance) {
                    Variance varOp = (Variance) op;
                    long biasCorrected = varOp.isBiasCorrected() ? 1L : 0L;
                    long[] packed = new long[iArgs.length + 1];
                    packed[0] = biasCorrected;
                    System.arraycopy(iArgs, 0, packed, 1, iArgs.length);
                    iArgs = packed;
                }
            }

            // BaseIndexAccumulation (FirstIndex, LastIndex, IAMax, IAMin, IMax, IMin) extends
            // BaseOp, not BaseReduceOp, so the branch above misses it. Pack dimensions into iArgs
            // (DSP slot-exec mirrors iArgs into block.getAxis() for LEGACY_INDEX_REDUCE), and
            // extraArgs (compare, eps, mode for FirstIndex/LastIndex) into tArgs.
            if (op instanceof BaseIndexAccumulation) {
                BaseIndexAccumulation idxOp = (BaseIndexAccumulation) op;
                long[] dims = idxOp.dimensionsArr();
                if (dims == null || dims.length == 0) {
                    INDArray dimensionz = idxOp.dimensions();
                    if (dimensionz != null && !dimensionz.isEmpty()) {
                        dims = dimensionz.toLongVector();
                    }
                }
                if (dims != null && dims.length > 0) {
                    iArgs = dims;
                }
                Object[] extras = idxOp.extraArgs();
                if (extras != null && extras.length > 0) {
                    double[] packedT = new double[extras.length];
                    for (int i = 0; i < extras.length; i++) {
                        packedT[i] = (extras[i] instanceof Number)
                            ? ((Number) extras[i]).doubleValue()
                            : 0.0;
                    }
                    tArgs = packedT;
                }
                bArgs = new boolean[]{idxOp.isKeepDims()};
            }

            // Legacy broadcast ops (BaseBroadcastOp, BaseBroadcastBoolOp) keep their broadcast axes
            // in dimension/dimensions, never in iArgs, while LegacyBroadcastOp and
            // LegacyBroadcastBoolOp read them from iArgs. With no axes the TAD is the whole of x, so
            // every broadcast whose y is smaller than x failed its TAD-length check
            // ("Length of broadcast TAD should be equal to length of Y operand, but got [256] vs [64]").
            if (!isCustomOp && op instanceof BroadcastOp) {
                long[] dims = broadcastAxes((BroadcastOp) op);
                if (dims != null && dims.length > 0) {
                    iArgs = dims;
                }
            }

            // Determine if all INT/LONG inputs are from external sources (constants/vars/placeholders).
            // When true, syncIntLongInputs() can skip commit() since external inputs don't need
            // GPU stream synchronization — they were loaded from CPU or synced before plan start.
            boolean allIntLongExternal = true;
            for (int i = 0; i < numInputs; i++) {
                if (inputSourceTypes[i] == DynamicShapeSlot.SOURCE_OP_OUTPUT) {
                    SameDiff sdVarOwner = externalInputOwners.containsKey(inputVarNames[i]) ?
                            externalInputOwners.get(inputVarNames[i]) : sd;
                    SDVariable sdVar = sdVarOwner.getVariable(inputVarNames[i]);
                    if (sdVar != null) {
                        DataType dt = sdVar.dataType();
                        if (dt == DataType.INT || dt == DataType.LONG || dt == DataType.BOOL) {
                            allIntLongExternal = false;
                            break;
                        }
                    }
                }
            }

            // requiresDynamic was already computed above, ahead of the zero-input static-shape
            // attempt, so it could gate that attempt. Re-used as-is from here on.

            // Begin with the intrinsic descriptor classification, then resolve
            // argument-driven versus tensor-driven forms for this invocation.
            // Operation names remain diagnostics-only.
            // Each op publishes its traits from its own DECLARE_TYPES/addTraits registration;
            // both compilers read that descriptor (OpTraits), so they share the semantics.
            long opTraits = OpTraits.of(opName);
            boolean fixedExtentTernaryInvocation =
                    (opTraits & OpTraits.TERNARY_ELEMENTWISE) != 0
                            && numInputs == 3;
            boolean dynamicOutputSize =
                    (opTraits & OpTraits.DYNAMIC_OUTPUT_SIZE) != 0
                            && !fixedExtentTernaryInvocation;
            // Whether the output shape reads input values is the op's own declaration, exactly as
            // NativePlanCompiler reads it. An op the native registry describes answers from its
            // descriptor even when it declares no trait (lstmLayer, gruCell): the type of an input
            // says nothing about what the shape function reads. Only an op with neither traits nor
            // a descriptor keeps the conservative INT/LONG reading.
            boolean describedNatively = opTraits != 0 || OpTraits.isRegistered(opName);
            boolean shapeDependsOnValues = describedNatively
                    ? (opTraits & OpTraits.VALUE_DEPENDENT_SHAPE) != 0
                    : hasIntLongInputs;

            if (shapeDependsOnValues) {
                boolean hasNoRuntimeInputs = numInputs == 0;
                boolean argumentShapedView =
                        (opTraits & OpTraits.VIEW_PRODUCING) != 0
                                && numInputs <= 1
                                && iArgs.length > 0;
                if (hasNoRuntimeInputs || argumentShapedView) {
                    shapeDependsOnValues = false;
                }
            }
            if (!shapeDependsOnValues) {
                boolean tensorAxisConcat =
                        (opTraits & OpTraits.CONCAT) != 0
                                && bArgs.length > 0
                                && bArgs[0];
                boolean tensorControlledView =
                        (opTraits & OpTraits.VIEW_PRODUCING) != 0
                                && (opTraits & OpTraits.DATA_DEPENDENT) != 0
                                && numInputs > 1
                                && iArgs.length == 0;
                boolean tensorControlledReduction =
                        (opTraits & OpTraits.REDUCTION) != 0
                                && (opTraits & OpTraits.DATA_DEPENDENT) != 0
                                && numInputs > 1;
                shapeDependsOnValues = tensorAxisConcat
                        || tensorControlledView
                        || tensorControlledReduction;
            }
            if (shapeDependsOnValues && opTraits != 0) {
                shapeDependsOnValues = OpTraits.shapeDependsOnInputValues(opName, numInputs, iArgs.length);
            }
            // A runtime-sized result necessarily requires fresh shape inference,
            // even when the descriptor's narrower VALUE_DEPENDENT_SHAPE bit is absent.
            shapeDependsOnValues |= dynamicOutputSize;

            DifferentialFunction slotOp = op;

            // Pre-compute opName hash for shape key computation (avoids String.hashCode per step)
            long opNameHash = opName.hashCode() * 0x9E3779B97F4A7C15L;

            slots[stepIdx] = DynamicShapeSlot.builder()
                    .opName(opName)
                    .op(slotOp)
                    .customOp(isCustomOp)
                    .legacyOpType(legacyOpType)
                    .legacyOpNum(legacyOpNum)
                    .controlFlowType(controlFlowType)
                    .inputSourceIndices(inputSourceIndices)
                    .inputSourceTypes(inputSourceTypes)
                    .inputVarNames(inputVarNames)
                    .outputSlotIndices(outputSlotIndices)
                    .outputVarNames(outputVarNames)
                    .optionalOutputMask(new boolean[numOutputs])
                    .iArgs(iArgs)
                    .sourceIArgs(sourceIArgs)
                    .tArgs(tArgs)
                    .bArgs(bArgs)
                    .dArgs(dArgs)
                    .sArgs(sArgs)
                    .staticOutputShapeInfos(staticOutputShapeInfos)
                    .needsIntLongSync(hasIntLongInputs)
                    .allIntLongInputsExternal(allIntLongExternal)
                    .requiresDynamicShapeInference(requiresDynamic)
                    .outputShapeDependsOnInputValues(shapeDependsOnValues)
                    .stepIndex(stepIdx)
                    .opNameHash(opNameHash)
                    .inputArraysBuffer(new INDArray[numInputs])
                    .build();

            // Attention op diagnostics: log all inputs with their sources, types, and shapes
            if ("onnx_multi_head_attention".equals(opNameLower) || "dot_product_attention_v2".equals(opNameLower)) {
                log.info("ATTN_OP_COMPILE: step={} op={} slot={} numInputs={} numOutputs={}",
                        stepIdx, opName, stepIdx, numInputs, numOutputs);
                for (int i = 0; i < numInputs; i++) {
                    int srcIdx = inputSourceIndices[i];
                    String srcType = inputSourceTypes[i] == DynamicShapeSlot.SOURCE_OP_OUTPUT ? "OP_OUTPUT" :
                            inputSourceTypes[i] == DynamicShapeSlot.SOURCE_CONSTANT ? "CONSTANT" :
                            inputSourceTypes[i] == DynamicShapeSlot.SOURCE_VARIABLE ? "VARIABLE" :
                            inputSourceTypes[i] == DynamicShapeSlot.SOURCE_PLACEHOLDER ? "PLACEHOLDER" : "UNKNOWN";
                    String extName = "";
                    String shapeStr = "?";
                    if (srcIdx < 0) {
                        int extIdx = -(srcIdx + 1);
                        extName = extIdx < externalInputKeys.size() ? externalInputKeys.get(extIdx) : "OUT_OF_RANGE";
                        // Try to get the actual array shape without triggering cross-device replication
                        INDArray arr = sd.peekArrForVarName(extName);
                        if (arr == null) {
                            // Try with :0 suffix stripped
                            String base = extName.contains(":") ? extName.substring(0, extName.lastIndexOf(':')) : extName;
                            arr = sd.peekArrForVarName(base);
                        }
                        shapeStr = arr != null ? Arrays.toString(arr.shape()) + " len=" + arr.length() : "NULL";
                    }
                    log.info("ATTN_OP_COMPILE:   input[{}] var='{}' srcIdx={} srcType={} extName='{}' shape={}",
                            i, inputVarNames[i], srcIdx, srcType, extName, shapeStr);
                }
            }
        }

        // ═══════════════════════════════════════════════════════════════════
        // Post-build structural validation — catch wiring bugs at compile time.
        //
        // This used to also re-check self-reference (input slot == this same step's own output
        // slot) across the final built slots[] array. That is now unreachable here: Step 4's own
        // per-input self-reference checks (above, in the main slot-building loop) throw
        // IllegalStateException immediately on the exact same condition -- computed from the same
        // varToOutputSlot map this validation's srcIndices/outSlots are themselves derived from --
        // so no slot with a self-referencing input can ever survive to reach this later sweep.
        // Removed rather than left as a redundant, now-dead safety net.
        // ═══════════════════════════════════════════════════════════════════
        {
            int forwardRefWarnings = 0;
            for (int stepIdx = 0; stepIdx < slots.length; stepIdx++) {
                DynamicShapeSlot slot = slots[stepIdx];
                if (slot == null) continue;
                int[] srcIndices = slot.getInputSourceIndices();
                int[] outSlots = slot.getOutputSlotIndices();
                if (srcIndices == null || outSlots == null) continue;

                for (int i = 0; i < srcIndices.length; i++) {
                    int srcIdx = srcIndices[i];
                    if (srcIdx < 0) continue;  // external input

                    // Forward reference: input from a later step (non-CF only)
                    int producerStep = srcIdx < slotProducerStep.length
                            ? slotProducerStep[srcIdx] : -1;
                    if (producerStep > stepIdx
                            && slot.getControlFlowType() == DynamicShapeSlot.CF_NONE) {
                        forwardRefWarnings++;
                        log.warn("DSP VALIDATION: FORWARD-REF at step {} ({}): "
                                + "input[{}] srcIdx={} produced by later step {} ({})",
                                stepIdx, slot.getOpName(), i, srcIdx,
                                producerStep,
                                slots[producerStep] != null
                                        ? slots[producerStep].getOpName() : "?");
                    }
                }
            }

            if (forwardRefWarnings > 0) {
                log.warn("DSP VALIDATION: {} forward reference(s) in non-CF ops — "
                        + "may cause NULL inputs at runtime", forwardRefWarnings);
            }
        }

        // Step 5: Mark output slots that are final outputs as never releasable
        Set<Integer> finalOutputSlots = new HashSet<>();
        for (String outputName : requestedOutputs) {
            Integer slot = varToOutputSlot.get(outputName);
            if (slot != null) {
                finalOutputSlots.add(slot);
                // Don't release final outputs
                slotLastConsumerStep[slot] = Integer.MAX_VALUE;
            }
        }

        // Demand-aware attention outputs: inference-only flash attention does not need
        // its scores/logits when those logical outputs have no consumers. Keep the
        // logical output positions intact, but tell native slot execution not to
        // allocate the O(sequence^2) tensors. Training, dropout, masked fallback, or
        // an explicitly requested/consumed aux output remains fully materialized.
        int optionalAttentionOutputs = 0;
        for (DynamicShapeSlot slot : slots) {
            if (slot == null || !"dot_product_attention_v2".equals(slot.getOpName())) {
                continue;
            }
            boolean[] bArgs = slot.getBArgs();
            boolean training = bArgs != null && bArgs.length > 1 && bArgs[1];
            boolean useFlash = bArgs == null || bArgs.length <= 2 || bArgs[2];
            // Native dot_product_attention_v2 applies dropout only when training && dropout > 0
            // (dot_product_attention_v2.cpp:455); at inference (!training), dead scores/logits/
            // dropoutMask outputs (indices 1..3) are never needed and can be elided.
            if (training || !useFlash) {
                continue;
            }
            int[] outputSlotsForOp = slot.getOutputSlotIndices();
            boolean[] optionalMask = slot.getOptionalOutputMask();
            for (int output = 1; output <= 3 && output < outputSlotsForOp.length
                    && output < optionalMask.length; output++) {
                int outputSlot = outputSlotsForOp[output];
                if (outputSlot >= 0 && slotLastConsumerStep[outputSlot] < 0) {
                    optionalMask[output] = true;
                    optionalAttentionOutputs++;
                }
            }
        }
        if (optionalAttentionOutputs > 0) {
            log.info("DSP compile: eliding {} dead dot_product_attention_v2 score/logit outputs",
                    optionalAttentionOutputs);
        }

        // Demand-aware ONNX multi-head attention outputs: present_key/present_value
        // (outputs 1/2) are documented optional (onnx_multi_head_attention.cpp:67-68)
        // and the native op already guards every write behind block.outputWidth() > 1 / > 2
        // (onnx_multi_head_attention.cpp:105-106,259-260,342,348,412,420) -- unlike
        // dot_product_attention_v2's score/logit matrices, there is no training/dropout/
        // flash-path gate here and no in-place cache-write aliasing (present_key/value are
        // a freshly concatenated [B, H, past+cur, D] buffer, never the same buffer as the
        // past_key/past_value inputs), so pure liveness is the whole safety condition: no
        // consumer in the graph, and (via slotLastConsumerStep's reuse of finalOutputSlots,
        // Step 5 above) not an explicitly requested/graph output either.
        int optionalMhaOutputs = 0;
        for (DynamicShapeSlot slot : slots) {
            if (slot == null || !"onnx_multi_head_attention".equals(slot.getOpName())) {
                continue;
            }
            int[] outputSlotsForOp = slot.getOutputSlotIndices();
            boolean[] optionalMask = slot.getOptionalOutputMask();
            for (int output = 1; output <= 2 && output < outputSlotsForOp.length
                    && output < optionalMask.length; output++) {
                int outputSlot = outputSlotsForOp[output];
                if (outputSlot >= 0 && slotLastConsumerStep[outputSlot] < 0) {
                    optionalMask[output] = true;
                    optionalMhaOutputs++;
                }
            }
        }
        if (optionalMhaOutputs > 0) {
            log.info("DSP compile: eliding {} dead onnx_multi_head_attention present_key/present_value outputs",
                    optionalMhaOutputs);
        }

        // Demand-aware recurrent prefix outputs: output 2 of gated_delta_rule_with_prefix and
        // causal_conv1d_with_prefix stores per-position state checkpoints [W, B, ...] needed only
        // for speculative-decoding verification rollback. When output 2 has no consumer in the
        // graph and is not a requested plan output (e.g. chunked prefill at L=2048 or non-MTP
        // single-token decode), eliding it avoids multi-GB dead checkpoint allocations and DRAM writes.
        int optionalRecurrentPrefixOutputs = 0;
        for (DynamicShapeSlot slot : slots) {
            if (slot == null) {
                continue;
            }
            String opName = slot.getOpName();
            if (!"gated_delta_rule_with_prefix".equals(opName)
                    && !"causal_conv1d_with_prefix".equals(opName)) {
                continue;
            }
            int[] outputSlotsForOp = slot.getOutputSlotIndices();
            boolean[] optionalMask = slot.getOptionalOutputMask();
            if (outputSlotsForOp.length > 2 && optionalMask.length > 2) {
                int outputSlot = outputSlotsForOp[2];
                if (outputSlot >= 0 && slotLastConsumerStep[outputSlot] < 0) {
                    optionalMask[2] = true;
                    optionalRecurrentPrefixOutputs++;
                }
            }
        }
        if (optionalRecurrentPrefixOutputs > 0) {
            log.info("DSP compile: eliding {} dead recurrent prefix checkpoint outputs",
                    optionalRecurrentPrefixOutputs);
        }

        // Step 6: Build releaseAtStep[][] from liveness analysis
        // For each step, collect which output slots become dead after that step
        Map<Integer, List<Integer>> releaseMap = new HashMap<>();
        for (int slotIdx = 0; slotIdx < totalOutputSlots; slotIdx++) {
            int lastStep = slotLastConsumerStep[slotIdx];
            if (lastStep >= 0 && lastStep < opNodes.size() && !finalOutputSlots.contains(slotIdx)) {
                releaseMap.computeIfAbsent(lastStep, k -> new ArrayList<>()).add(slotIdx);
            }
        }

        int[][] releaseAtStep = new int[opNodes.size()][];
        for (int step = 0; step < opNodes.size(); step++) {
            List<Integer> toRelease = releaseMap.get(step);
            if (toRelease != null && !toRelease.isEmpty()) {
                releaseAtStep[step] = toRelease.stream().mapToInt(Integer::intValue).toArray();
            } else {
                releaseAtStep[step] = new int[0];
            }
        }

        // Step 6b: Compute dependency graph for async parallel execution.
        // For each step, determine which previous steps must complete before it can start
        // (predecessors), and which future steps depend on it (successors).
        // Also compute consumer counts per output slot for release tracking.
        int numSteps = opNodes.size();
        int[] predecessorCounts = new int[numSteps];
        int[][] predecessorsArr = new int[numSteps][];
        int[] consumerCounts = new int[totalOutputSlots];

        // Build predecessor edges: for each step's inputs, find the producing step
        @SuppressWarnings("unchecked")
        Set<Integer>[] predSets = new Set[numSteps];
        @SuppressWarnings("unchecked")
        List<Integer>[] succLists = new List[numSteps];
        for (int i = 0; i < numSteps; i++) {
            predSets[i] = new HashSet<>();
            succLists[i] = new ArrayList<>();
        }

        for (int stepIdx = 0; stepIdx < numSteps; stepIdx++) {
            DynamicShapeSlot slot = slots[stepIdx];
            int[] srcIndices = slot.getInputSourceIndices();
            for (int srcIdx : srcIndices) {
                if (srcIdx >= 0) {
                    // This input comes from output slot srcIdx
                    int producerStep = slotProducerStep[srcIdx];
                    if (producerStep >= 0 && producerStep != stepIdx) {
                        predSets[stepIdx].add(producerStep);
                    }
                    // Increment consumer count for this output slot
                    consumerCounts[srcIdx]++;
                }
            }
        }

        // Build successor lists and predecessor arrays
        List<Integer> rootSlotList = new ArrayList<>();
        for (int stepIdx = 0; stepIdx < numSteps; stepIdx++) {
            Set<Integer> preds = predSets[stepIdx];
            predecessorCounts[stepIdx] = preds.size();
            predecessorsArr[stepIdx] = preds.stream().mapToInt(Integer::intValue).toArray();
            if (preds.isEmpty()) {
                rootSlotList.add(stepIdx);
            }
            for (int pred : preds) {
                succLists[pred].add(stepIdx);
            }
        }

        int[][] successorsArr = new int[numSteps][];
        for (int i = 0; i < numSteps; i++) {
            successorsArr[i] = succLists[i].stream().mapToInt(Integer::intValue).toArray();
        }
        int[] rootSlots = rootSlotList.stream().mapToInt(Integer::intValue).toArray();

        // Mark final output slots as having MAX consumer count so they're never freed by async path
        for (int slotIdx : finalOutputSlots) {
            consumerCounts[slotIdx] = Integer.MAX_VALUE;
        }

        // Step 6c: Detect loop regions and wire control flow
        // Merge-shape gating check: every CF_MERGE the native executor will see must be either
        // (a) a while loop's Merge, fed by a NextIteration (the loop-region case built below), or
        // (b) a plain If/else Merge, fed by Switch output(s) sharing one predicate -- directly, or
        // through the branch bodies built on them (the
        // shape SameDiff.ifCond()/ControlFlow.ifCond() always builds: switchOp(...) per captured
        // variable, then sd.merge(trueOut, falseOut) -- no Enter/Exit at all).
        //
        // (b) needs no native change and no Java-side region: NativeDynamicShapePlan_segments.cpp's
        // slot-by-slot dispatch already implements Switch/Merge generically off each slot's own
        // controlFlowType, not off loopRegions_/isLoopMerge: CF_SWITCH reads its predicate and marks
        // the untaken output's slot dead (slotIsDead_); CF_MERGE selects the first non-dead input;
        // "Dead propagation for regular ops in CF graphs" skips (never executes) any op reading a
        // dead input, for every op, loop body or if-branch alike. Segmentation never fuses a
        // control-flow slot into a capturable/compiled range either: isFunctionalReplayable() (the
        // single source of truth isCapturable() defers to) excludes any slot whose controlFlowType
        // != CF_NONE outright, so a Switch/Merge is always its own non-capturable, slot-by-slot
        // segment boundary -- loop or not. See ADR-0153.
        //
        // A Merge that is neither is an unrecognized/unsupported control-flow shape (not something
        // SameDiff's own graph builders produce) and still falls back to the standard path.
        if (hasControlFlow) {
            // "Fed by" is transitive through ordinary ops: ifCond builds each branch body on a Switch
            // output (trueOut = mul(switch:1, 2)), so the Merge reads the branch's last op, not the
            // Switch itself. Walk each Merge input back through its producers and stop at the first
            // Switch or NextIteration on every path (a nested region's own Merge stops the walk too).
            Map<Integer, Integer> producerOfOutputSlot = new HashMap<>();
            for (int s = 0; s < numSteps; s++) {
                for (int out : slots[s].getOutputSlotIndices()) {
                    if (out >= 0) producerOfOutputSlot.put(out, s);
                }
            }
            for (int stepIdx = 0; stepIdx < numSteps; stepIdx++) {
                if (slots[stepIdx].getControlFlowType() != DynamicShapeSlot.CF_MERGE) continue;
                boolean fedByNextIteration = false;
                boolean fedBySwitch = false;
                Deque<Integer> pending = new ArrayDeque<>();
                Set<Integer> visitedSteps = new HashSet<>();
                for (int mi : slots[stepIdx].getInputSourceIndices()) {
                    Integer producer = mi >= 0 ? producerOfOutputSlot.get(mi) : null;
                    if (producer != null) pending.add(producer);
                }
                while (!pending.isEmpty()) {
                    int producer = pending.poll();
                    if (!visitedSteps.add(producer)) continue;
                    byte cf = slots[producer].getControlFlowType();
                    if (cf == DynamicShapeSlot.CF_NEXT_ITERATION) {
                        fedByNextIteration = true;
                        continue;
                    }
                    if (cf == DynamicShapeSlot.CF_SWITCH) {
                        fedBySwitch = true;
                        continue;
                    }
                    if (cf == DynamicShapeSlot.CF_MERGE) continue;
                    for (int in : slots[producer].getInputSourceIndices()) {
                        Integer upstream = in >= 0 ? producerOfOutputSlot.get(in) : null;
                        if (upstream != null) pending.add(upstream);
                    }
                }
                if (!fedByNextIteration && !fedBySwitch) {
                    log.warn("DSP compile: plan contains a Merge (slot {}) fed by neither a " +
                            "NextIteration (while loop) nor a Switch (if/else) — unrecognized " +
                            "control-flow shape. Falling back to the standard execution path.",
                            stepIdx);
                    return null;
                }
            }
        }

        // One region per while loop: its Merges (each fed by a NextIteration), grouped by the
        // predicate of the Switches that read them. The region spans the loop's block (Step 1b)
        // from its first Merge to its last NextIteration, and each of its NextIterations loops
        // back to that first Merge. The native executor derives the same regions from the
        // wiring (DspLoopStructure.h).
        List<DynamicShapePlan.LoopRegion> loopRegionsList = new ArrayList<>();
        if (hasControlFlow) {
            Map<Integer, Integer> stepOfOutputSlot = new HashMap<>();
            for (int s = 0; s < numSteps; s++) {
                for (int oi : slots[s].getOutputSlotIndices()) {
                    if (oi >= 0) stepOfOutputSlot.put(oi, s);
                }
            }
            Map<Integer, List<Integer>> mergesByPredicate = new LinkedHashMap<>();
            Map<Integer, List<Integer>> switchesByPredicate = new HashMap<>();
            for (int s = 0; s < numSteps; s++) {
                if (slots[s].getControlFlowType() != DynamicShapeSlot.CF_SWITCH) continue;
                int[] switchInputs = slots[s].getInputSourceIndices();
                if (switchInputs.length < 2) continue;
                Integer dataStep = stepOfOutputSlot.get(switchInputs[0]);
                if (dataStep == null || !isLoopMerge(slots, dataStep, stepOfOutputSlot)) continue;
                mergesByPredicate.computeIfAbsent(switchInputs[1], k -> new ArrayList<>()).add(dataStep);
                switchesByPredicate.computeIfAbsent(switchInputs[1], k -> new ArrayList<>()).add(s);
            }

            List<int[]> loops = new ArrayList<>();
            for (Map.Entry<Integer, List<Integer>> loop : mergesByPredicate.entrySet()) {
                List<Integer> merges = loop.getValue();
                List<Integer> switches = switchesByPredicate.get(loop.getKey());
                Set<Integer> mergeInputs = new HashSet<>();
                for (int merge : merges) {
                    for (int mi : slots[merge].getInputSourceIndices()) mergeInputs.add(mi);
                }
                Set<Integer> falseOutputs = new HashSet<>();
                for (int sw : switches) falseOutputs.add(slots[sw].getOutputSlotIndices()[0]);
                int firstMerge = Collections.min(merges);
                int lastNextIteration = -1;
                int lastExit = -1;
                for (int s = 0; s < numSteps; s++) {
                    int cf = slots[s].getControlFlowType();
                    if (cf == DynamicShapeSlot.CF_NEXT_ITERATION
                            && mergeInputs.contains(slots[s].getOutputSlotIndices()[0])) {
                        lastNextIteration = s;
                        slots[s].setLoopBackTarget(firstMerge);
                    } else if (cf == DynamicShapeSlot.CF_EXIT && slots[s].getInputSourceIndices().length > 0
                            && falseOutputs.contains(slots[s].getInputSourceIndices()[0])) {
                        lastExit = s;
                    }
                }
                loops.add(new int[]{firstMerge, Collections.min(switches), lastNextIteration,
                        lastExit >= 0 ? lastExit : lastNextIteration, Collections.max(switches) + 1});
            }
            // Outer loops first, so a nested loop's block takes its own region index
            loops.sort(Comparator.comparingInt(l -> l[0]));
            for (int[] l : loops) {
                int regionIdx = loopRegionsList.size();
                loopRegionsList.add(new DynamicShapePlan.LoopRegion(l[0], l[1], l[2], l[3], l[4], l[2]));
                for (int s = l[0]; s <= Math.max(l[2], l[3]); s++) {
                    slots[s].setLoopRegionIndex(regionIdx);
                }
                log.debug("Loop region {}: firstMerge={}, switch={}, lastNextIter={}, lastExit={}",
                        regionIdx, l[0], l[1], l[2], l[3]);
            }

            // Release what a loop's block produces once the loop is over, at its last Exit;
            // inner loops first, so an outer loop moves its nested loops' outputs to its own end
            for (int li = loops.size() - 1; li >= 0; li--) {
                int[] l = loops.get(li);
                Set<Integer> loopBodyOutputSlots = new HashSet<>();
                for (int s = l[0]; s <= l[2]; s++) {
                    for (int oi : slots[s].getOutputSlotIndices()) {
                        if (oi >= 0 && !finalOutputSlots.contains(oi)) loopBodyOutputSlots.add(oi);
                    }
                }
                for (int s = 0; s < numSteps; s++) {
                    if (releaseAtStep[s].length > 0) {
                        List<Integer> filtered = new ArrayList<>();
                        for (int r : releaseAtStep[s]) {
                            if (!loopBodyOutputSlots.contains(r)) filtered.add(r);
                        }
                        if (filtered.size() != releaseAtStep[s].length)
                            releaseAtStep[s] = filtered.stream().mapToInt(Integer::intValue).toArray();
                    }
                }
                int releaseStep = Math.max(l[2], l[3]);
                Set<Integer> combined = new LinkedHashSet<>();
                for (int r : releaseAtStep[releaseStep]) combined.add(r);
                combined.addAll(loopBodyOutputSlots);
                releaseAtStep[releaseStep] = combined.stream().mapToInt(Integer::intValue).toArray();
            }
        }
        DynamicShapePlan.LoopRegion[] loopRegions = loopRegionsList.isEmpty() ? null :
                loopRegionsList.toArray(new DynamicShapePlan.LoopRegion[0]);

        // Step 7: OpContext pool — executor uses a small rotating pool instead of
        // pre-allocating one per op (avoids native heap corruption from bulk close).
        OpContext[] opContextPool = new OpContext[0];

        // Step 8: Build output name → slot index map for O(1) output collection.
        // LinkedHashMap preserves insertion order (= requestedOutputs iteration order)
        // so serialize() writes indices in the same order as getRequestedOutputs().
        //
        // If any requested output is an external input (placeholder, variable, or constant)
        // with no producing op, Step 1d above already synthesized an identity passthrough slot
        // for it (externalOutputPassthroughNames). Any name that is STILL neither an op output
        // nor in that map is a genuinely unsupported shape -- leave DSP before serialization so
        // the standard SameDiff path resolves the caller-owned array, exactly as before Step 1d
        // existed.
        Set<String> externalInputSet = new HashSet<>(externalInputKeys);
        for (String outputName : requestedOutputs) {
            if (!varToOutputSlot.containsKey(outputName)
                    && !externalOutputPassthroughNames.containsKey(outputName)
                    && externalInputSet.contains(outputName)) {
                log.debug("DSP compile: requested output '{}' is an external input (not an op output) " +
                        "with no synthesized passthrough slot. Falling back to standard path.", outputName);
                return null;
            }
        }

        Map<String, Integer> outputNameToSlotIndex = new LinkedHashMap<>();
        List<String> missingOutputs = new ArrayList<>();
        for (String outputName : requestedOutputs) {
            String passthroughName = externalOutputPassthroughNames.get(outputName);
            Integer slot = passthroughName != null
                    ? varToOutputSlot.get(passthroughName)
                    : varToOutputSlot.get(outputName);
            if (slot != null) {
                outputNameToSlotIndex.put(outputName, slot);
                // Log first 5 output mappings and any k_rope/v_heads for diagnosis
                if (outputNameToSlotIndex.size() <= 5 || outputName.startsWith("k_rope") || outputName.startsWith("v_heads")) {
                    // Find which op produces this variable and trace its inputs
                    String producerInfo = "unknown";
                    String inputInfo = "";
                    for (int pi = 0; pi < opNodes.size(); pi++) {
                        for (String ov : opNodes.get(pi).getOutputVariables()) {
                            if (ov.equals(outputName)) {
                                producerInfo = opNodes.get(pi).getOperationName() + " (step " + pi + ")";
                                // Also log input variables and their slots
                                StringBuilder sb = new StringBuilder();
                                for (String iv : opNodes.get(pi).getInputVariables()) {
                                    Integer ivSlot = varToOutputSlot.get(iv);
                                    sb.append(iv).append("->slot").append(ivSlot != null ? ivSlot : "EXT").append(" ");
                                }
                                inputInfo = sb.toString();
                                break;
                            }
                        }
                    }
                    log.info("DSP compile: output '{}' -> slot {} (producer: {} inputs: [{}])", outputName, slot, producerInfo, inputInfo);
                }
            } else {
                missingOutputs.add(outputName);
                log.error("DSP compile: requested output '{}' has no valid producer/output slot", outputName);
            }
        }
        if (!missingOutputs.isEmpty()) {
            throw new IllegalStateException(
                    "DSP compile rejected unresolved requested output(s): " + missingOutputs +
                    ". Only explicit external passthrough outputs may leave DSP before native serialization.");
        }

        log.debug("DynamicShapePlan compiled: {} ops, {} output slots, {} external inputs, {} final outputs, {} root slots",
                slots.length, totalOutputSlots, externalInputKeys.size(), requestedOutputs.size(), rootSlots.length);

        // Log external input discovery for frozen tracking / lineage diagnostics. The scan looks up
        // every external input's array, so it runs only when the diagnostics are logged.
        if (log.isDebugEnabled()) {
        int placeholderCount = 0, constantCount = 0, variableCount = 0;
        for (int i = 0; i < externalInputKeys.size(); i++) {
            byte srcType = externalInputSourceTypes.get(i);
            if (srcType == DynamicShapeSlot.SOURCE_PLACEHOLDER) placeholderCount++;
            else if (srcType == DynamicShapeSlot.SOURCE_CONSTANT) constantCount++;
            else if (srcType == DynamicShapeSlot.SOURCE_VARIABLE) variableCount++;
        }
        log.debug("EXT_INPUT_DISCOVER: {} total ({} constants, {} variables, {} placeholders)",
                externalInputKeys.size(), constantCount, variableCount, placeholderCount);
        // Log all external input names
        for (int i = 0; i < externalInputKeys.size(); i++) {
            byte srcType = externalInputSourceTypes.get(i);
            String typeStr = srcType == DynamicShapeSlot.SOURCE_CONSTANT ? "CONSTANT" :
                    srcType == DynamicShapeSlot.SOURCE_VARIABLE ? "VARIABLE" :
                    srcType == DynamicShapeSlot.SOURCE_PLACEHOLDER ? "PLACEHOLDER" : "UNKNOWN";
            log.debug("EXT_INPUT_DISCOVER: {} idx={} name=\"{}\"", typeStr, i, externalInputKeys.get(i));
        }
        // Log placeholder names (these are the dynamic inputs that change per step)
        for (int i = 0; i < externalInputKeys.size(); i++) {
            if (externalInputSourceTypes.get(i) == DynamicShapeSlot.SOURCE_PLACEHOLDER) {
                log.debug("EXT_INPUT_DISCOVER: placeholder idx={} name=\"{}\"", i, externalInputKeys.get(i));
            }
        }
        // Log CONSTANT and VARIABLE ext inputs that have empty/null arrays (these are problematic
        // for attention ops where inputs 4-5 should be past_key/past_value but are empty constants)
        for (int i = 0; i < externalInputKeys.size(); i++) {
            byte srcType = externalInputSourceTypes.get(i);
            if (srcType == DynamicShapeSlot.SOURCE_CONSTANT || srcType == DynamicShapeSlot.SOURCE_VARIABLE) {
                String extName = externalInputKeys.get(i);
                INDArray arr = sd.peekArrForVarName(extName);
                if (arr == null) {
                    String base = extName.contains(":") ? extName.substring(0, extName.lastIndexOf(':')) : extName;
                    arr = sd.peekArrForVarName(base);
                }
                if (arr == null || arr.isEmpty() || arr.length() == 0) {
                    String typeStr = srcType == DynamicShapeSlot.SOURCE_CONSTANT ? "CONSTANT" : "VARIABLE";
                    log.debug("EXT_INPUT_DISCOVER: EMPTY_{} idx={} name=\"{}\" shape={}",
                            typeStr, i, extName,
                            arr != null ? Arrays.toString(arr.shape()) : "[]");
                }
            }
        }
        }

        // Log op type histogram
        Map<String, Integer> allOpTypes = new TreeMap<>();
        for (DynamicShapeSlot slot : slots) {
            allOpTypes.merge(slot.getOpName(), 1, Integer::sum);
        }
        log.info("Op type histogram ({} total): {}", slots.length, allOpTypes);

        // Build source types byte array from list
        byte[] extSourceTypes = new byte[externalInputSourceTypes.size()];
        for (int i = 0; i < extSourceTypes.length; i++) {
            extSourceTypes[i] = externalInputSourceTypes.get(i);
        }

        // Measure external input sizes for device-affinity placement. Constants and
        // variables with large arrays anchor their first consumer to the device that
        // stores them; placeholders stay dynamic.
        long[] externalInputBytesArr = new long[externalInputKeys.size()];
        // The device each constant/variable lives on: placement anchors on where this plan's
        // weights are (DynamicShapePlan.weightResidentDevice), not on process-wide counters.
        int[] externalInputDevicesArr = new int[externalInputKeys.size()];
        Arrays.fill(externalInputDevicesArr, -1);
        for (int i = 0; i < externalInputKeys.size(); i++) {
            byte srcType = externalInputSourceTypes.get(i);
            if (srcType != DynamicShapeSlot.SOURCE_CONSTANT
                    && srcType != DynamicShapeSlot.SOURCE_VARIABLE) {
                continue;
            }
            String extName = externalInputKeys.get(i);
            SameDiff extNameOwner = externalInputOwners.containsKey(extName) ? externalInputOwners.get(extName) : sd;
            // extNameOwner's own variable map was never renamed -- only the lookup KEY was
            // prefixed at splice time -- so look it up by the bare name. stripInvokePrefix is a
            // no-op for any name that was never invoke-renamed (e.g. a plain top-level name
            // owned directly by `sd`), so this is safe unconditionally.
            // Peek resident array without triggering DeviceLocalNDArray replication onto the
            // calling thread's device so externalInputDevicesArr records the weight's true GPU.
            String bareExtName = stripInvokePrefix(extName);
            INDArray arr = extNameOwner.peekArrForVarName(bareExtName);
            DevicePinning pin = extNameOwner.getVariablePinning(bareExtName);
            if (arr == null || pin == null) {
                String base = extName.contains(":")
                        ? extName.substring(0, extName.lastIndexOf(':')) : extName;
                SameDiff baseOwner = externalInputOwners.containsKey(base) ? externalInputOwners.get(base) : sd;
                String bareBase = stripInvokePrefix(base);
                if (arr == null) {
                    arr = baseOwner.peekArrForVarName(bareBase);
                }
                if (pin == null) {
                    pin = baseOwner.getVariablePinning(bareBase);
                }
            }
            if (arr != null && !arr.isEmpty()) {
                externalInputBytesArr[i] = (long) arr.dataType().width() * arr.length();
                if (arr.data() != null && arr.data().isHybrid()
                        && arr.data().asHybrid().getOwnerDevice() != null
                        && arr.data().asHybrid().getOwnerDevice().getDeviceType() == DeviceType.CPU) {
                    externalInputDevicesArr[i] = DynamicShapePlan.CPU_SPILLOVER_DEVICE_ID;
                } else {
                    Integer arrDevice = Nd4j.getAffinityManager().getDeviceForArray(arr);
                    externalInputDevicesArr[i] = arrDevice != null ? arrDevice : -1;
                }
            }
            if (pin != null && pin.getPolicy() == DevicePinPolicy.EXPLICIT && pin.getExplicitDeviceId() >= 0) {
                externalInputDevicesArr[i] = pin.getExplicitDeviceId();
            }
        }

        DynamicShapePlan plan = new DynamicShapePlan(
                slots,
                totalOutputSlots,
                releaseAtStep,
                opContextPool,
                externalInputKeys.toArray(new String[0]),
                extSourceTypes,
                externalInputBytesArr,
                requestedOutputs,
                outputNameToSlotIndex,
                hasControlFlow,
                loopRegions,
                predecessorCounts,
                predecessorsArr,
                successorsArr,
                consumerCounts,
                rootSlots
        );
        if (!externalInputOwners.isEmpty()) {
            plan.setExternalInputOwners(externalInputOwners);
        }
        plan.setExternalInputDevices(externalInputDevicesArr);

        if (log.isDebugEnabled()) {
            // formatPlan renders one line per slot (MBs for LLM-scale plans) — slf4j
            // placeholders only defer FORMATTING, not argument evaluation, so guard it.
            if (log.isDebugEnabled()) {
                log.debug("Plan structure:\n{}", PlanIntrospection.formatPlan(plan));
            }
        }

        // Explicit device placement (disabled by default). Once applied it is authoritative:
        // the automatic DynamicShapePlan.assignDevices()/reassignDevices() keep these devices.
        if (Boolean.getBoolean(ND4JSystemProperties.PLACEMENT_ENABLED)
                || sd.getPlacementStrategy() != null) {
            DevicePlacementPlanner.PlacementStrategy strategy = sd.getPlacementStrategy() != null
                    ? sd.getPlacementStrategy()
                    : DevicePlacementPlanner.PlacementStrategy.fromProperty(System.getProperty(
                    ND4JSystemProperties.PLACEMENT_STRATEGY));
            DevicePlacementPlanner.PlacementPlan placement = DevicePlacementPlanner.plan(plan, sd, strategy);
            DevicePlacementPlanner.applyPlan(plan, placement);
        }

        return plan;
    }

    /**
     * Reorder an acyclic non-control-flow op list via two-wave hysteresis Kahn topological
     * scheduling so independent capturable ops are grouped into contiguous ranges rather than
     * interleaved with non-capturable ops (e.g. tensor-controlled strided_slice / dynamic-output
     * ops). Preserves every data (RAW), explicit control (dependsOnOperations), and stateful /
     * RNG / in-place (WAR/WAW/RAW across view alias classes) dependency.
     */
    private static List<ExecutionNode> coalesceCapturableSchedule(List<ExecutionNode> opNodes) {
        final int n = opNodes.size();
        boolean[] capturable = new boolean[n];
        boolean[] isBarrier = new boolean[n];
        boolean[] isView = new boolean[n];

        for (int i = 0; i < n; i++) {
            ExecutionNode node = opNodes.get(i);
            if (node.getNodeType() == ExecutionNode.ExecutionNodeType.CONTROL_FLOW_OP) {
                return opNodes;
            }
            DifferentialFunction op = node.getOperation();
            if (op == null || op instanceof BaseTensorOp) {
                return opNodes;
            }
            String opName = op.opName();
            long opTraits = opName != null ? OpTraits.of(opName) : 0L;
            int numInputs = node.getInputVariables().size();
            boolean fixedExtentTernary = (opTraits & OpTraits.TERNARY_ELEMENTWISE) != 0 && numInputs == 3;
            boolean dynamicOutputSize = (opTraits & OpTraits.DYNAMIC_OUTPUT_SIZE) != 0 && !fixedExtentTernary;
            boolean runtimeSlice = (opTraits & OpTraits.SLICE) != 0
                    && (opTraits & OpTraits.VALUE_DEPENDENT_SHAPE) != 0
                    && numInputs > 1;
            boolean hostLoop = (opTraits & OpTraits.NATIVE_HOST_LOOP) != 0;
            capturable[i] = !dynamicOutputSize && !runtimeSlice && !hostLoop;
            isView[i] = (opTraits & OpTraits.VIEW_PRODUCING) != 0;
            boolean customWritesInput = false;
            if (op instanceof CustomOp) {
                CustomOp cop = (CustomOp) op;
                if (cop.isInplaceCall()) {
                    customWritesInput = true;
                } else {
                    for (int inp = 0; inp < numInputs; inp++) {
                        if (cop.writesInputInPlace(inp, numInputs)) {
                            customWritesInput = true;
                            break;
                        }
                    }
                }
            }
            isBarrier[i] = (opTraits & OpTraits.STATEFUL) != 0
                    || op instanceof BaseRandomOp
                    || customWritesInput;
        }

        int origTransitions = 0;
        for (int i = 1; i < n; i++) {
            if (capturable[i] != capturable[i - 1]) {
                origTransitions++;
            }
        }
        if (origTransitions <= 2) {
            return opNodes;
        }

        Map<String, Integer> varProducer = new HashMap<>(n * 2);
        Map<String, Integer> opNameToIdx = new HashMap<>(n * 2);
        for (int i = 0; i < n; i++) {
            ExecutionNode node = opNodes.get(i);
            if (node.getOperationName() != null) {
                opNameToIdx.putIfAbsent(node.getOperationName(), i);
            }
            for (String outVar : node.getOutputVariables()) {
                if (varProducer.put(outVar, i) != null) {
                    // Duplicate output variable name — let Step 3 report the exact collision error.
                    return opNodes;
                }
            }
        }

        @SuppressWarnings("unchecked")
        List<Integer>[] adj = new ArrayList[n];
        @SuppressWarnings("unchecked")
        Set<Integer>[] adjSet = new HashSet[n];
        for (int i = 0; i < n; i++) {
            adj[i] = new ArrayList<>(4);
            adjSet[i] = new HashSet<>(8);
        }
        int[] inDegree = new int[n];

        // Helper to add a deduplicated forward edge u -> v.
        for (int v = 0; v < n; v++) {
            ExecutionNode node = opNodes.get(v);
            for (String inVar : node.getInputVariables()) {
                Integer u = varProducer.get(inVar);
                if (u != null && u != v && adjSet[u].add(v)) {
                    adj[u].add(v);
                    inDegree[v]++;
                }
            }
            Set<String> deps = node.getDependsOnOperations();
            if (deps != null && !deps.isEmpty()) {
                for (String depName : deps) {
                    Integer u = opNameToIdx.get(depName);
                    if (u != null && u != v && adjSet[u].add(v)) {
                        adj[u].add(v);
                        inDegree[v]++;
                    }
                }
            }
        }

        // Preserve strict ordering around stateful / RNG / in-place barriers across alias classes.
        boolean anyBarrier = false;
        for (int i = 0; i < n; i++) {
            if (isBarrier[i]) {
                anyBarrier = true;
                break;
            }
        }
        if (anyBarrier) {
            Map<String, String> aliasParent = new HashMap<>(n * 2);
            Map<String, List<Integer>> varTouchers = new HashMap<>(n * 2);
            for (int i = 0; i < n; i++) {
                ExecutionNode node = opNodes.get(i);
                List<String> ins = node.getInputVariables();
                List<String> outs = node.getOutputVariables();
                for (String v : ins) {
                    aliasParent.putIfAbsent(v, v);
                    varTouchers.computeIfAbsent(v, k -> new ArrayList<>()).add(i);
                }
                for (String v : outs) {
                    aliasParent.putIfAbsent(v, v);
                    varTouchers.computeIfAbsent(v, k -> new ArrayList<>()).add(i);
                }
                if (isView[i] && !ins.isEmpty() && !outs.isEmpty()) {
                    String rIn = findAliasRoot(aliasParent, ins.get(0));
                    for (String outVar : outs) {
                        String rOut = findAliasRoot(aliasParent, outVar);
                        if (!rIn.equals(rOut)) {
                            aliasParent.put(rOut, rIn);
                        }
                    }
                }
            }
            Map<String, List<Integer>> classTouchers = new HashMap<>();
            for (Map.Entry<String, List<Integer>> e : varTouchers.entrySet()) {
                String root = findAliasRoot(aliasParent, e.getKey());
                classTouchers.computeIfAbsent(root, k -> new ArrayList<>()).addAll(e.getValue());
            }

            int prevBarrier = -1;
            for (int u = 0; u < n; u++) {
                if (!isBarrier[u]) {
                    continue;
                }
                if (prevBarrier >= 0 && adjSet[prevBarrier].add(u)) {
                    adj[prevBarrier].add(u);
                    inDegree[u]++;
                }
                prevBarrier = u;

                ExecutionNode node = opNodes.get(u);
                Set<String> touchedRoots = new HashSet<>();
                for (String v : node.getInputVariables()) {
                    touchedRoots.add(findAliasRoot(aliasParent, v));
                }
                for (String v : node.getOutputVariables()) {
                    touchedRoots.add(findAliasRoot(aliasParent, v));
                }
                for (String root : touchedRoots) {
                    List<Integer> nodesInClass = classTouchers.get(root);
                    if (nodesInClass == null) {
                        continue;
                    }
                    for (int other : nodesInClass) {
                        if (other < u) {
                            if (adjSet[other].add(u)) {
                                adj[other].add(u);
                                inDegree[u]++;
                            }
                        } else if (other > u) {
                            if (adjSet[u].add(other)) {
                                adj[u].add(other);
                                inDegree[other]++;
                            }
                        }
                    }
                }
            }
        }

        // LIFO consumer-locality stack for capturable ops: when an op u finishes and unblocks
        // direct consumer(s) v (e.g. reduce_mean -> subtract -> mean_square -> add -> sqrt ->
        // divide -> multiply -> add -> Snake1D -> conv1d), pushing v on top of readyCap keeps
        // producer-consumer chains contiguous (even after GraphOptimizer rewrites append new ops
        // at higher indices) and finishes one parallel branch (e.g. HiFi-GAN/ISTFTNet ResBlock)
        // before starting sibling branches — preserving fusion patterns and L2/L3 cache locality.
        Deque<Integer> readyCap = new ArrayDeque<>();
        PriorityQueue<Integer> readyNonCap = new PriorityQueue<>();
        for (int i = n - 1; i >= 0; i--) {
            if (inDegree[i] == 0 && capturable[i]) {
                readyCap.push(i);
            }
        }
        for (int i = 0; i < n; i++) {
            if (inDegree[i] == 0 && !capturable[i]) {
                readyNonCap.add(i);
            }
        }

        int[] order = new int[n];
        int emitted = 0;
        boolean modeCapturable = !readyCap.isEmpty();
        List<Integer> newlyReadyCap = new ArrayList<>(4);
        while (!readyCap.isEmpty() || !readyNonCap.isEmpty()) {
            int u;
            if (modeCapturable) {
                if (!readyCap.isEmpty()) {
                    u = readyCap.pop();
                } else {
                    modeCapturable = false;
                    u = readyNonCap.poll();
                }
            } else {
                if (!readyNonCap.isEmpty()) {
                    u = readyNonCap.poll();
                } else {
                    modeCapturable = true;
                    u = readyCap.pop();
                }
            }
            order[emitted++] = u;
            newlyReadyCap.clear();
            for (int v : adj[u]) {
                if (--inDegree[v] == 0) {
                    if (capturable[v]) {
                        newlyReadyCap.add(v);
                    } else {
                        readyNonCap.add(v);
                    }
                }
            }
            if (newlyReadyCap.size() == 1) {
                readyCap.push(newlyReadyCap.get(0));
            } else if (newlyReadyCap.size() > 1) {
                Collections.sort(newlyReadyCap);
                for (int k = newlyReadyCap.size() - 1; k >= 0; k--) {
                    readyCap.push(newlyReadyCap.get(k));
                }
            }
        }

        if (emitted != n) {
            return opNodes;
        }

        int newTransitions = 0;
        for (int i = 1; i < n; i++) {
            if (capturable[order[i]] != capturable[order[i - 1]]) {
                newTransitions++;
            }
        }
        if (newTransitions >= origTransitions) {
            return opNodes;
        }

        List<ExecutionNode> reordered = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            reordered.add(opNodes.get(order[i]));
        }
        log.info("DSP compile: capturability-aware schedule reduced transitions {} -> {} across {} ops",
                origTransitions, newTransitions, n);
        return reordered;
    }

    private static String findAliasRoot(Map<String, String> parent, String key) {
        String cur = key;
        while (true) {
            String p = parent.get(cur);
            if (p == null || p.equals(cur)) {
                break;
            }
            cur = p;
        }
        String walk = key;
        while (!walk.equals(cur)) {
            String next = parent.get(walk);
            parent.put(walk, cur);
            walk = next;
        }
        return cur;
    }
}
