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

internal object QLinearHelpers {

    fun dequantize(
        sd: SameDiff,
        tag: String,
        x: SDVariable,
        scale: SDVariable,
        zeroPoint: SDVariable?
    ): SDVariable {
        val computeType = if (scale.dataType().isFPType()) scale.dataType() else DataType.FLOAT
        val xFloat = x.castTo(computeType)
        val scaleCast = if (scale.dataType() == computeType) scale else scale.castTo(computeType)
        val shifted = if (zeroPoint != null) {
            sd.math.sub("${tag}_shift", xFloat, zeroPoint.castTo(computeType))
        } else {
            xFloat
        }
        return sd.math.mul("${tag}_dequant", shifted, scaleCast)
    }

    fun requantize(
        sd: SameDiff,
        tag: String,
        outputName: String,
        value: SDVariable,
        scale: SDVariable,
        zeroPoint: SDVariable?,
        fallbackDtype: DataType = DataType.UINT8
    ): SDVariable {
        val computeType = if (value.dataType().isFPType()) value.dataType() else DataType.FLOAT
        val scaleCast = if (scale.dataType() == computeType) scale else scale.castTo(computeType)
        val scaled = sd.math.div("${tag}_scaled", value, scaleCast)
        val rounded = sd.math.round("${tag}_rounded", scaled)
        val shifted = if (zeroPoint != null) {
            sd.math.add("${tag}_shifted", rounded, zeroPoint.castTo(computeType))
        } else {
            rounded
        }
        val outputDtype = zeroPoint?.dataType() ?: fallbackDtype
        val (minVal, maxVal) = rangeFor(outputDtype)
        val clamped = sd.math.clipByValue("${tag}_clamped", shifted, minVal, maxVal)
        return clamped.castTo(outputDtype).rename(outputName)
    }

    fun rangeFor(dtype: DataType): Pair<Double, Double> = when (dtype) {
        DataType.INT8 -> Pair(-128.0, 127.0)
        DataType.UINT8 -> Pair(0.0, 255.0)
        DataType.INT16 -> Pair(-32768.0, 32767.0)
        DataType.UINT16 -> Pair(0.0, 65535.0)
        DataType.INT32 -> Pair(-2147483648.0, 2147483647.0)
        else -> Pair(0.0, 255.0)
    }

    fun optInput(sd: SameDiff, inputs: List<String>, idx: Int): SDVariable? {
        return if (inputs.size > idx && inputs[idx].isNotEmpty()) sd.getVariable(inputs[idx]) else null
    }
}

/**
 * Implementation of {@code com.microsoft::QLinearAdd}.
 * Inputs: (A, A_scale, A_zero_point, B, B_scale, B_zero_point, C_scale, C_zero_point)
 */
@PreHookRule(nodeNames = [], opNames = ["QLinearAdd"], frameworkName = "onnx")
class QLinearAdd : PreImportHook {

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
        val a = sd.getVariable(inputs[0])
        val aScale = sd.getVariable(inputs[1])
        val aZp = QLinearHelpers.optInput(sd, inputs, 2)
        val b = sd.getVariable(inputs[3])
        val bScale = sd.getVariable(inputs[4])
        val bZp = QLinearHelpers.optInput(sd, inputs, 5)
        val cScale = sd.getVariable(inputs[6])
        val cZp = QLinearHelpers.optInput(sd, inputs, 7)

        val aDeq = QLinearHelpers.dequantize(sd, "${opName}_a", a, aScale, aZp)
        val bDeq = QLinearHelpers.dequantize(sd, "${opName}_b", b, bScale, bZp)
        val sum = sd.math.add("${opName}_sum", aDeq, bDeq)
        val out = QLinearHelpers.requantize(sd, opName, outputNames[0], sum, cScale, cZp, a.dataType())
        return mapOf(outputNames[0] to listOf(out))
    }
}

/**
 * Implementation of {@code com.microsoft::QLinearMul}.
 * Inputs: (A, A_scale, A_zero_point, B, B_scale, B_zero_point, C_scale, C_zero_point)
 */
@PreHookRule(nodeNames = [], opNames = ["QLinearMul"], frameworkName = "onnx")
class QLinearMul : PreImportHook {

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
        val a = sd.getVariable(inputs[0])
        val aScale = sd.getVariable(inputs[1])
        val aZp = QLinearHelpers.optInput(sd, inputs, 2)
        val b = sd.getVariable(inputs[3])
        val bScale = sd.getVariable(inputs[4])
        val bZp = QLinearHelpers.optInput(sd, inputs, 5)
        val cScale = sd.getVariable(inputs[6])
        val cZp = QLinearHelpers.optInput(sd, inputs, 7)

        val aDeq = QLinearHelpers.dequantize(sd, "${opName}_a", a, aScale, aZp)
        val bDeq = QLinearHelpers.dequantize(sd, "${opName}_b", b, bScale, bZp)
        val prod = sd.math.mul("${opName}_prod", aDeq, bDeq)
        val out = QLinearHelpers.requantize(sd, opName, outputNames[0], prod, cScale, cZp, a.dataType())
        return mapOf(outputNames[0] to listOf(out))
    }
}

/**
 * Implementation of {@code com.microsoft::QLinearConcat}.
 * Inputs: (Y_scale, Y_zero_point, X0, X0_scale, X0_zero_point, X1, X1_scale, X1_zero_point, ...)
 */
@PreHookRule(nodeNames = [], opNames = ["QLinearConcat"], frameworkName = "onnx")
class QLinearConcat : PreImportHook {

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
        val yScale = sd.getVariable(inputs[0])
        val yZp = QLinearHelpers.optInput(sd, inputs, 1)
        val axis = (attributes.getOrDefault("axis", 0L) as Number).toInt()

        val dequantized = mutableListOf<SDVariable>()
        var idx = 2
        var part = 0
        while (idx + 2 < inputs.size) {
            val xi = sd.getVariable(inputs[idx])
            val xiScale = sd.getVariable(inputs[idx + 1])
            val xiZp = QLinearHelpers.optInput(sd, inputs, idx + 2)
            dequantized.add(QLinearHelpers.dequantize(sd, "${opName}_in$part", xi, xiScale, xiZp))
            idx += 3
            part++
        }
        if (dequantized.isEmpty()) {
            throw IllegalArgumentException("QLinearConcat ($opName): expected at least one (X, scale, zp) triple")
        }

        val concatenated = if (dequantized.size == 1) {
            dequantized[0]
        } else {
            sd.concat("${opName}_concat", axis, *dequantized.toTypedArray())
        }
        val out = QLinearHelpers.requantize(sd, opName, outputNames[0], concatenated, yScale, yZp)
        return mapOf(outputNames[0] to listOf(out))
    }
}

/**
 * Implementation of {@code com.microsoft::QLinearLeakyRelu}.
 * Inputs: (X, X_scale, X_zero_point, Y_scale, Y_zero_point)
 */
@PreHookRule(nodeNames = [], opNames = ["QLinearLeakyRelu"], frameworkName = "onnx")
class QLinearLeakyRelu : PreImportHook {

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
        val xScale = sd.getVariable(inputs[1])
        val xZp = QLinearHelpers.optInput(sd, inputs, 2)
        val yScale = QLinearHelpers.optInput(sd, inputs, 3) ?: xScale
        val yZp = QLinearHelpers.optInput(sd, inputs, 4) ?: xZp
        val alpha = (attributes.getOrDefault("alpha", 0.01) as Number).toDouble()

        val xDeq = QLinearHelpers.dequantize(sd, "${opName}_x", x, xScale, xZp)
        val act = sd.nn.leakyRelu("${opName}_lrelu", xDeq, alpha)
        val out = QLinearHelpers.requantize(sd, opName, outputNames[0], act, yScale, yZp, x.dataType())
        return mapOf(outputNames[0] to listOf(out))
    }
}

/**
 * Implementation of {@code com.microsoft::QLinearSigmoid}.
 * Inputs: (X, X_scale, X_zero_point, Y_scale, Y_zero_point)
 */
@PreHookRule(nodeNames = [], opNames = ["QLinearSigmoid"], frameworkName = "onnx")
class QLinearSigmoid : PreImportHook {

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
        val xScale = sd.getVariable(inputs[1])
        val xZp = QLinearHelpers.optInput(sd, inputs, 2)
        val yScale = QLinearHelpers.optInput(sd, inputs, 3) ?: xScale
        val yZp = QLinearHelpers.optInput(sd, inputs, 4) ?: xZp

        val xDeq = QLinearHelpers.dequantize(sd, "${opName}_x", x, xScale, xZp)
        val act = sd.nn.sigmoid("${opName}_sigmoid", xDeq)
        val out = QLinearHelpers.requantize(sd, opName, outputNames[0], act, yScale, yZp, x.dataType())
        return mapOf(outputNames[0] to listOf(out))
    }
}
