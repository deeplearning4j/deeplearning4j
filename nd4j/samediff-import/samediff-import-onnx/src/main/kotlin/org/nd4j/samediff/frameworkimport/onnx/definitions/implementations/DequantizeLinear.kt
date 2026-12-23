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
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of ONNX DequantizeLinear operation with per-tensor and per-axis broadcasting.
 *
 * ONNX DequantizeLinear spec: https://github.com/onnx/onnx/blob/main/docs/Operators.md#DequantizeLinear
 */
@PreHookRule(nodeNames = [], opNames = ["DequantizeLinear"], frameworkName = "onnx")
class DequantizeLinear : PreImportHook {

    override fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String, List<SDVariable>> {
        val opName = op.name
        val inputs = op.inputsToOp

        val x = sd.getVariable(inputs[0])
        val rawScale = sd.getVariable(inputs[1])
        val rawZeroPoint = QLinearHelpers.optInput(sd, inputs, 2)
        val axis = (attributes.getOrDefault("axis", 1L) as Number).toInt()

        val computeType = if (rawScale.dataType().isFPType()) rawScale.dataType() else DataType.FLOAT
        val xFloat = x.castTo(computeType)
        val scale = QuantizeLinear.alignPerAxisParam(sd, "${opName}_scale", rawScale.castTo(computeType), x, axis, rawScale)

        val output = if (rawZeroPoint != null) {
            val zp = QuantizeLinear.alignPerAxisParam(sd, "${opName}_zp", rawZeroPoint.castTo(computeType), x, axis, rawZeroPoint)
            val shifted = sd.math.sub("${opName}_shift", xFloat, zp)
            sd.math.mul(outputNames[0], shifted, scale)
        } else {
            sd.math.mul(outputNames[0], xFloat, scale)
        }

        return mapOf(outputNames[0] to listOf(output))
    }
}
