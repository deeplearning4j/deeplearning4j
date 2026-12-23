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
 * Implementation of ONNX QuantizeLinear operation with per-tensor and per-axis broadcasting.
 *
 * ONNX QuantizeLinear spec: https://github.com/onnx/onnx/blob/main/docs/Operators.md#QuantizeLinear
 */
@PreHookRule(nodeNames = [], opNames = ["QuantizeLinear"], frameworkName = "onnx")
class QuantizeLinear : PreImportHook {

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
        val saturate = (attributes.getOrDefault("saturate", 1L) as Number).toInt()
        val outputDtypeAttr = (attributes["output_dtype"] as? Number)?.toInt()

        val outputDtype = rawZeroPoint?.dataType() ?: when (outputDtypeAttr) {
            2 -> DataType.UINT8
            3 -> DataType.INT8
            4 -> DataType.UINT16
            5 -> DataType.INT16
            6 -> DataType.INT32
            else -> DataType.UINT8
        }

        val computeType = if (x.dataType().isFPType()) x.dataType() else DataType.FLOAT
        val scale = alignPerAxisParam(sd, "${opName}_scale", rawScale.castTo(computeType), x, axis, rawScale)

        val scaled = sd.math.div("${opName}_scaled", x.castTo(computeType), scale)
        val rounded = sd.math.round("${opName}_rounded", scaled)

        var result = if (rawZeroPoint != null) {
            val zp = alignPerAxisParam(sd, "${opName}_zp", rawZeroPoint.castTo(computeType), x, axis, rawZeroPoint)
            sd.math.add("${opName}_shifted", rounded, zp)
        } else {
            rounded
        }

        if (saturate == 1) {
            val (minVal, maxVal) = QLinearHelpers.rangeFor(outputDtype)
            result = sd.math.clipByValue("${opName}_saturated", result, minVal, maxVal)
        }

        val output = result.castTo(outputDtype).rename(outputNames[0])
        return mapOf(outputNames[0] to listOf(output))
    }

    companion object {
        internal fun alignPerAxisParam(
            sd: SameDiff,
            tag: String,
            param: SDVariable,
            target: SDVariable,
            axis: Int,
            rawParam: SDVariable = param
        ): SDVariable {
            val pShape = rawParam.shape ?: rawParam.arr?.shape() ?: param.shape ?: param.arr?.shape()
            if (pShape == null || pShape.size != 1 || pShape[0] <= 1L) {
                return param
            }
            val tShape = target.shape ?: target.arr?.shape()
            if (tShape != null && tShape.isNotEmpty()) {
                val rank = tShape.size
                val normAxis = if (axis < 0) axis + rank else axis
                if (normAxis in 0 until rank && normAxis != rank - 1) {
                    val newShape = LongArray(rank) { i -> if (i == normAxis) -1L else 1L }
                    return sd.reshape("${tag}_align", param, *newShape)
                }
            }
            return param
        }
    }
}
