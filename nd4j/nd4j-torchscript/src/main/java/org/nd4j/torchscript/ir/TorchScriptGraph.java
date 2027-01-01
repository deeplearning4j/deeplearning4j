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

package org.nd4j.torchscript.ir;

import lombok.Builder;
import lombok.Data;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Queue;
import java.util.Set;

/**
 * Parsed representation of a TorchScript computation graph.
 */
@Data
@Builder
public class TorchScriptGraph {

    /**
     * Name of the graph/module
     */
    private String name;

    /**
     * List of nodes (operations) in the graph
     */
    @Builder.Default
    private List<TorchScriptNode> nodes = new ArrayList<>();

    /**
     * Graph input values
     */
    @Builder.Default
    private List<TorchScriptValue> inputs = new ArrayList<>();

    /**
     * Graph output values
     */
    @Builder.Default
    private List<TorchScriptValue> outputs = new ArrayList<>();

    /**
     * Map of all values by name
     */
    @Builder.Default
    private Map<String, TorchScriptValue> values = new LinkedHashMap<>();

    /**
     * Whether this is from a traced model (vs scripted)
     */
    @Builder.Default
    private boolean isTraced = true;

    /**
     * Subgraphs (for control flow in scripted models)
     */
    @Builder.Default
    private List<TorchScriptGraph> subgraphs = new ArrayList<>();

    /**
     * Get nodes in topological order using Kahn's algorithm in O(V + E).
     *
     * @return topologically sorted nodes
     */
    public List<TorchScriptNode> topologicalSort() {
        if (nodes.isEmpty()) {
            return new ArrayList<>();
        }

        // Map every output value name to the node that produces it
        Map<String, TorchScriptNode> producerByValue = new HashMap<>();
        for (TorchScriptNode node : nodes) {
            for (String out : node.getOutputNames()) {
                if (out != null) {
                    producerByValue.put(out, node);
                }
            }
        }

        // Build adjacency list (producer -> consumers) and exact in-degree counts
        Map<TorchScriptNode, List<TorchScriptNode>> consumers = new IdentityHashMap<>();
        Map<TorchScriptNode, Integer> inDegree = new IdentityHashMap<>();
        for (TorchScriptNode node : nodes) {
            consumers.put(node, new ArrayList<>());
            inDegree.put(node, 0);
        }

        for (TorchScriptNode node : nodes) {
            Set<TorchScriptNode> seenProducers = Collections.newSetFromMap(new IdentityHashMap<>());
            for (String inputName : node.getInputNames()) {
                if (inputName == null) {
                    continue;
                }
                TorchScriptNode producer = producerByValue.get(inputName);
                if (producer != null && producer != node && seenProducers.add(producer)) {
                    consumers.get(producer).add(node);
                    inDegree.put(node, inDegree.get(node) + 1);
                }
            }
        }

        // Seed queue with all nodes whose dependencies are already satisfied (in-degree 0)
        Queue<TorchScriptNode> ready = new ArrayDeque<>();
        for (TorchScriptNode node : nodes) {
            if (inDegree.get(node) == 0) {
                ready.add(node);
            }
        }

        List<TorchScriptNode> sorted = new ArrayList<>(nodes.size());
        Set<TorchScriptNode> emitted = Collections.newSetFromMap(new IdentityHashMap<>());

        while (!ready.isEmpty()) {
            TorchScriptNode current = ready.poll();
            if (!emitted.add(current)) {
                continue;
            }
            sorted.add(current);

            for (TorchScriptNode consumer : consumers.get(current)) {
                int remaining = inDegree.get(consumer) - 1;
                inDegree.put(consumer, remaining);
                if (remaining == 0) {
                    ready.add(consumer);
                }
            }
        }

        // Append any residual nodes (e.g. cyclic references) in original order so nothing is silently dropped
        if (sorted.size() < nodes.size()) {
            for (TorchScriptNode node : nodes) {
                if (!emitted.contains(node)) {
                    sorted.add(node);
                }
            }
        }

        return sorted;
    }

    /**
     * Get a node by name.
     *
     * @param name node name
     * @return the node or null
     */
    public TorchScriptNode getNode(String name) {
        if (name == null) {
            return null;
        }
        for (TorchScriptNode node : nodes) {
            if (name.equals(node.getName())) {
                return node;
            }
        }
        return null;
    }

    /**
     * Get nodes by operation type.
     *
     * @param opType operation type (e.g., "aten::conv2d")
     * @return list of matching nodes
     */
    public List<TorchScriptNode> getNodesByOp(String opType) {
        List<TorchScriptNode> result = new ArrayList<>();
        if (opType == null) {
            return result;
        }
        for (TorchScriptNode node : nodes) {
            if (opType.equals(node.getOpType())) {
                result.add(node);
            }
        }
        return result;
    }

    /**
     * Get nodes by schema name (without namespace).
     *
     * @param schemaName schema name (e.g., "conv2d")
     * @return list of matching nodes
     */
    public List<TorchScriptNode> getNodesBySchema(String schemaName) {
        List<TorchScriptNode> result = new ArrayList<>();
        if (schemaName == null) {
            return result;
        }
        for (TorchScriptNode node : nodes) {
            if (schemaName.equals(node.getSchemaName())) {
                result.add(node);
            }
        }
        return result;
    }

    /**
     * Get a value by name.
     *
     * @param name value name
     * @return the value or null
     */
    public TorchScriptValue getValue(String name) {
        return name == null ? null : values.get(name);
    }

    /**
     * Add a node to the graph.
     *
     * @param node the node to add
     */
    public void addNode(TorchScriptNode node) {
        nodes.add(node);
    }

    /**
     * Add a value to the graph.
     *
     * @param value the value to add
     */
    public void addValue(TorchScriptValue value) {
        if (value != null && value.getName() != null) {
            values.put(value.getName(), value);
        }
    }

    /**
     * Get all parameter values.
     *
     * @return list of parameter values
     */
    public List<TorchScriptValue> getParameters() {
        List<TorchScriptValue> params = new ArrayList<>();
        for (TorchScriptValue value : values.values()) {
            if (value.isParameter()) {
                params.add(value);
            }
        }
        return params;
    }

    /**
     * Get all buffer values.
     *
     * @return list of buffer values
     */
    public List<TorchScriptValue> getBuffers() {
        List<TorchScriptValue> buffers = new ArrayList<>();
        for (TorchScriptValue value : values.values()) {
            if (value.isBuffer()) {
                buffers.add(value);
            }
        }
        return buffers;
    }

    /**
     * Count nodes by operation type.
     *
     * @return map of op type to count
     */
    public Map<String, Integer> countNodesByOp() {
        Map<String, Integer> counts = new HashMap<>();
        for (TorchScriptNode node : nodes) {
            String op = node.getOpType();
            counts.put(op, counts.getOrDefault(op, 0) + 1);
        }
        return counts;
    }

    /**
     * Get the total number of nodes.
     *
     * @return node count
     */
    public int getNodeCount() {
        return nodes.size();
    }

    /**
     * Check if the graph has control flow (subgraphs).
     *
     * @return true if there are subgraphs
     */
    public boolean hasControlFlow() {
        return !subgraphs.isEmpty();
    }
}
