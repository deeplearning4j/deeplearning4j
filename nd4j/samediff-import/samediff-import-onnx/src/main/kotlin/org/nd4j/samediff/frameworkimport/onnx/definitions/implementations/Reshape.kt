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
package org.nd4j.samediff.frameworkimport.onnx.definitions.implementations

import org.nd4j.autodiff.samediff.SDVariable
import org.nd4j.autodiff.samediff.SameDiff
import org.nd4j.autodiff.samediff.internal.SameDiffOp
import org.nd4j.linalg.api.ops.impl.shape.ReshapeNoCopy as Nd4jReshapeNoCopy
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implements ONNX Reshape operation.
 *
 * ONNX Reshape semantics (default, allowzero=0):
 * - A value of 0 in the shape means "copy the corresponding dimension from input"
 * - A value of -1 means "infer this dimension from the total element count"
 *
 * ONNX Reshape semantics (allowzero=1, opset >= 14):
 * - A value of 0 in the shape means the dimension is literally 0 (empty tensor)
 * - A value of -1 still means "infer this dimension"; a shape holding both a 0 and a -1 is invalid
 *
 * Both are reshape_no_copy's: the hook passes allowzero as the op's bArg 0 and the native shape
 * function resolves the shape at runtime, for a constant or a computed shape alike.
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [],opNames = ["Reshape"],frameworkName = "onnx")
class Reshape : PreImportHook  {

    override fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String, List<SDVariable>> {
        val inputVariable = sd.getVariable(op.inputsToOp[0])

        // ONNX opset 14+ allowzero attribute: when 1, 0 means literal zero dimension (empty tensor)
        // Default is 0, meaning 0 = copy from input (standard ONNX Reshape behavior)
        val allowZero = (attributes["allowzero"] as? Long ?: 0L) != 0L

        // Older attributes based shape
        val shapeAttr = attributes["shape"]
        if (shapeAttr != null && shapeAttr is List<*> && shapeAttr.isNotEmpty()) {
            @Suppress("UNCHECKED_CAST")
            val newShape = shapeAttr as List<Int>
            val shapeArr = newShape.toIntArray().map { input -> input.toLong() }.toLongArray()
            val finalOutput = sd.updateVariableNameAndReference(
                Nd4jReshapeNoCopy(sd, inputVariable, shapeArr, 'c', allowZero).outputVariable(),
                outputNames[0]
            )
            return mapOf(outputNames[0] to listOf(finalOutput))
        } else {
            // Shape from the second input tensor, resolved by the native shape function at runtime.
            val shapeVarName = op.inputsToOp[1]
            val shapeVar = sd.getVariable(shapeVarName)
            val finalOutput = sd.updateVariableNameAndReference(
                Nd4jReshapeNoCopy(sd, inputVariable, shapeVar, allowZero).outputVariable(),
                outputNames[0]
            )
            return mapOf(outputNames[0] to listOf(finalOutput))
        }
    }
}
