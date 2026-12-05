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

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanCompiler;
import org.nd4j.autodiff.samediff.execution.ExecutionNode;
import org.nd4j.autodiff.samediff.execution.ForwardExecutionDAG;
import org.nd4j.autodiff.samediff.execution.FrameInfo;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.transforms.same.Identity;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Covers {@link DynamicShapePlanCompiler#compile(SameDiff, ForwardExecutionDAG, Set)}'s
 * graph-structure-error handling. These three shapes (duplicate output producer, a direct
 * self-reference, and a null operation reference on a node that reached the main slot-building
 * loop) are genuine graph-construction bugs, never produced by {@code SameDiff}'s own public
 * graph-building API (its 1:1 name-to-{@code Variable} model makes a duplicate producer or a
 * self-reference structurally impossible to build through the normal API, and every node
 * {@code ForwardExecutionDAGBuilder} emits for a {@code STANDARD_OP}/{@code CONTROL_FLOW_OP} node
 * carries a real {@code DifferentialFunction}). Reproducing them therefore requires constructing
 * a malformed {@link ForwardExecutionDAG} directly through its and {@link ExecutionNode}'s public
 * Lombok all-args constructors, bypassing normal graph construction entirely — the same low-level
 * style {@code DspUnresolvedOutputTest} uses for a {@link org.nd4j.autodiff.samediff.execution.DynamicShapePlan}-level
 * structural check.
 *
 * <p>{@code compile()} used to handle all three by logging a warning/error and silently
 * {@code return null}-ing back to the standard interpreted path, hiding the bug. It now throws
 * {@link IllegalStateException} immediately, naming the offending variable/op/step.
 */
@Tag(TagNames.FULL_CI)
@DisplayName("DSP compile() graph-structure-error throws")
public class DspGraphStructureErrorTest {

    /**
     * Two distinct {@code ExecutionNode}s both declaring the same output variable name. Left
     * unchecked this would alias both ops' output slots onto one buffer. {@code compile()}'s
     * Step 3 (output-slot assignment) must throw before ever reaching Step 4's input wiring.
     */
    @Test
    @DisplayName("Duplicate output-variable producer throws IllegalStateException")
    public void testDuplicateOutputProducerThrows() {
        SameDiff sd = SameDiff.create();
        sd.placeHolder("x", DataType.DOUBLE, 2, 2);

        ExecutionNode node1 = new ExecutionNode(
                "op1", new Identity(),
                Collections.singletonList("x"), Collections.singletonList("dup"),
                new HashSet<>(), ExecutionNode.ExecutionNodeType.STANDARD_OP, FrameInfo.OUTER_FRAME);
        ExecutionNode node2 = new ExecutionNode(
                "op2", new Identity(),
                Collections.singletonList("x"), Collections.singletonList("dup"),
                new HashSet<>(), ExecutionNode.ExecutionNodeType.STANDARD_OP, FrameInfo.OUTER_FRAME);

        Map<String, ExecutionNode> operationNodes = new HashMap<>();
        operationNodes.put("op1", node1);
        operationNodes.put("op2", node2);
        Map<String, String> variableProducers = new HashMap<>();
        variableProducers.put("dup", "op1");
        Map<String, Set<String>> variableConsumers = new HashMap<>();
        variableConsumers.put("x", new HashSet<>(Arrays.asList("op1", "op2")));

        ForwardExecutionDAG dag = new ForwardExecutionDAG(
                Arrays.asList(node1, node2),
                operationNodes,
                variableProducers,
                variableConsumers,
                Collections.singleton("x"),
                Collections.emptySet(),
                Collections.emptySet());

        IllegalStateException error = assertThrows(IllegalStateException.class,
                () -> DynamicShapePlanCompiler.compile(sd, dag, Collections.singleton("dup")));
        assertTrue(error.getMessage().contains("collision"),
                "expected 'collision' in message, got: " + error.getMessage());
        assertTrue(error.getMessage().contains("dup"),
                "expected the colliding variable name 'dup' in message, got: " + error.getMessage());
    }

    /**
     * A single {@code ExecutionNode} whose input list and output list both contain the identical
     * variable name — a direct self-reference (the op would read its own not-yet-produced
     * output). {@code compile()}'s Step 4 input-wiring loop must detect and throw on this before
     * emitting any {@code DynamicShapeSlot}.
     */
    @Test
    @DisplayName("Direct self-reference throws IllegalStateException")
    public void testSelfReferenceThrows() {
        SameDiff sd = SameDiff.create();

        ExecutionNode node = new ExecutionNode(
                "selfOp", new Identity(),
                Collections.singletonList("selfOut"), Collections.singletonList("selfOut"),
                new HashSet<>(), ExecutionNode.ExecutionNodeType.STANDARD_OP, FrameInfo.OUTER_FRAME);

        Map<String, ExecutionNode> operationNodes = Collections.singletonMap("selfOp", node);
        Map<String, String> variableProducers = Collections.singletonMap("selfOut", "selfOp");
        Map<String, Set<String>> variableConsumers =
                Collections.singletonMap("selfOut", Collections.singleton("selfOp"));

        ForwardExecutionDAG dag = new ForwardExecutionDAG(
                Collections.singletonList(node),
                operationNodes,
                variableProducers,
                variableConsumers,
                Collections.emptySet(),
                Collections.emptySet(),
                Collections.emptySet());

        IllegalStateException error = assertThrows(IllegalStateException.class,
                () -> DynamicShapePlanCompiler.compile(sd, dag, Collections.singleton("selfOut")));
        assertTrue(error.getMessage().contains("self-reference"),
                "expected 'self-reference' in message, got: " + error.getMessage());
        assertTrue(error.getMessage().contains("selfOut"),
                "expected the self-referencing variable name 'selfOut' in message, got: " + error.getMessage());
    }

    /**
     * A {@code STANDARD_OP} node whose {@code operation} reference is {@code null} — reachable
     * because {@code classifyExecutionOrder} (Step 1) only null-checks {@code getOperation()}
     * before its own switch/merge/{@code ExternalErrorsFunction} classification, and otherwise
     * passes a null-operation node through unchanged into {@code opNodes}. This models a
     * {@code ForwardExecutionDAGBuilder} that resolved an op name to a {@code SameDiffOp} whose
     * own {@code DifferentialFunction} reference was never populated — a graph-construction bug
     * upstream of the compiler, not an unsupported-but-valid shape. Step 4 must throw the moment
     * it reaches this node, naming it and its step index.
     */
    @Test
    @DisplayName("Null operation reference throws IllegalStateException")
    public void testNullOperationReferenceThrows() {
        SameDiff sd = SameDiff.create();
        sd.placeHolder("x", DataType.DOUBLE, 2, 2);

        ExecutionNode node = new ExecutionNode(
                "nullOp", null,
                Collections.singletonList("x"), Collections.singletonList("y"),
                new HashSet<>(), ExecutionNode.ExecutionNodeType.STANDARD_OP, FrameInfo.OUTER_FRAME);

        Map<String, ExecutionNode> operationNodes = Collections.singletonMap("nullOp", node);
        Map<String, String> variableProducers = Collections.singletonMap("y", "nullOp");
        Map<String, Set<String>> variableConsumers =
                Collections.singletonMap("x", Collections.singleton("nullOp"));

        ForwardExecutionDAG dag = new ForwardExecutionDAG(
                Collections.singletonList(node),
                operationNodes,
                variableProducers,
                variableConsumers,
                Collections.singleton("x"),
                Collections.emptySet(),
                Collections.emptySet());

        IllegalStateException error = assertThrows(IllegalStateException.class,
                () -> DynamicShapePlanCompiler.compile(sd, dag, Collections.singleton("y")));
        assertTrue(error.getMessage().contains("null operation"),
                "expected 'null operation' in message, got: " + error.getMessage());
        assertTrue(error.getMessage().contains("nullOp"),
                "expected the offending node name 'nullOp' in message, got: " + error.getMessage());
    }
}
