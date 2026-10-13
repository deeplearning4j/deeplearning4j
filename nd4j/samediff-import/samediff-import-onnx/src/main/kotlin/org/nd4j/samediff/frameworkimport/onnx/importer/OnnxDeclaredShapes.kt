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
package org.nd4j.samediff.frameworkimport.onnx.importer

import onnx.Onnx

/**
 * Tensor shapes declared by the ONNX graph that this thread is importing: graph inputs, outputs and
 * value_info, including those of If and Loop subgraphs.
 *
 * Import hooks see only SameDiff variables, and an intermediate variable has no shape until the graph
 * runs. A hook whose lowering depends on a rank, such as RotaryEmbedding with its 3D and 4D inputs,
 * has nowhere else to learn it. [OnnxFrameworkImporter.runImport] publishes the shapes while the
 * import runs.
 */
object OnnxDeclaredShapes {

    private val declared = ThreadLocal<Map<String, LongArray>>()

    /**
     * The declared dims of [name], with -1 for a symbolic dim. Null if the graph declares no shape for
     * [name], or if no import is running on this thread.
     */
    @JvmStatic
    fun of(name: String): LongArray? = declared.get()?.get(name)

    internal fun published(): Map<String, LongArray>? = declared.get()

    internal fun publish(graph: Onnx.GraphProto) {
        val shapes = HashMap<String, LongArray>()
        collect(graph, shapes)
        declared.set(shapes)
    }

    internal fun restore(previous: Map<String, LongArray>?) {
        if (previous == null) declared.remove() else declared.set(previous)
    }

    private fun collect(graph: Onnx.GraphProto, shapes: MutableMap<String, LongArray>) {
        for (info in graph.inputList + graph.valueInfoList + graph.outputList) {
            val type = info.type
            if (!type.hasTensorType() || !type.tensorType.hasShape()) continue
            shapes[info.name] = type.tensorType.shape.dimList
                .map { if (it.hasDimValue()) it.dimValue else -1L }
                .toLongArray()
        }
        for (node in graph.nodeList) {
            for (attribute in node.attributeList) {
                if (attribute.hasG()) collect(attribute.g, shapes)
                attribute.graphsList.forEach { collect(it, shapes) }
            }
        }
    }
}
