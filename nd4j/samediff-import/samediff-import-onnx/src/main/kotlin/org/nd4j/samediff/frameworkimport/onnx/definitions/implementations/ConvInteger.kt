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
import org.nd4j.enums.PadMode
import org.nd4j.enums.WeightsFormat
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of ONNX ConvInteger operation (1D and 2D).
 *
 * ONNX ConvInteger spec: https://github.com/onnx/onnx/blob/main/docs/Operators.md#ConvInteger
 *
 * Performs integer convolution with zero-point handling:
 * Y = (X - x_zero_point) conv (W - w_zero_point)
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["ConvInteger"], frameworkName = "onnx")
class ConvInteger : PreImportHook {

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

        val x = sd.getVariable(op.inputsToOp[0])
        val w = sd.getVariable(op.inputsToOp[1])
        val xZeroPoint = if (op.inputsToOp.size > 2 && op.inputsToOp[2].isNotEmpty()) sd.getVariable(op.inputsToOp[2]) else null
        val wZeroPoint = if (op.inputsToOp.size > 3 && op.inputsToOp[3].isNotEmpty()) sd.getVariable(op.inputsToOp[3]) else null

        val autoPad = attributes.getOrDefault("auto_pad", "NOTSET") as? String ?: "NOTSET"
        val group = (attributes.getOrDefault("group", 1L) as Number).toInt()
        val kernelShape = getIntList(attributes, "kernel_shape", listOf())
        val wShape = w.shape
        val spatialDims = when {
            wShape != null && wShape.size >= 3 -> wShape.size - 2
            kernelShape.isNotEmpty() -> kernelShape.size
            else -> 2
        }

        // Subtract zero points in FLOAT (exact for 8-bit integer products up to 2^24)
        var xFloat = x.castTo(DataType.FLOAT)
        if (xZeroPoint != null) {
            xFloat = sd.math.sub("${opName}_x_shift", xFloat, xZeroPoint.castTo(DataType.FLOAT))
        }

        var wFloat = w.castTo(DataType.FLOAT)
        if (wZeroPoint != null) {
            var wzp = wZeroPoint.castTo(DataType.FLOAT)
            val wzpShape = wZeroPoint.shape
            if (wzpShape != null && wzpShape.size == 1 && wzpShape[0] > 1) {
                wzp = if (spatialDims == 1) sd.reshape("${opName}_wzp", wzp, -1, 1, 1)
                else sd.reshape("${opName}_wzp", wzp, -1, 1, 1, 1)
            }
            wFloat = sd.math.sub("${opName}_w_shift", wFloat, wzp)
        }

        val isSame = autoPad == "SAME_UPPER" || autoPad == "SAME_LOWER"
        val paddingMode = if (isSame) PaddingMode.SAME else PaddingMode.VALID

        val convResult: SDVariable = if (spatialDims == 1) {
            val strides = getIntList(attributes, "strides", listOf(1))
            val dilations = getIntList(attributes, "dilations", listOf(1))
            val pads = getIntList(attributes, "pads", listOf(0, 0))
            val pLeft = pads.getOrElse(0) { 0 }
            val pRight = pads.getOrElse(1) { pLeft }
            val kW = if (kernelShape.isNotEmpty()) kernelShape[0] else wShape?.get(2)?.toInt() ?: 1

            var xIn = xFloat
            val explicitAsym = !isSame && (pLeft != pRight)
            if (explicitAsym) {
                val padSpec = sd.constant(Nd4j.createFromArray(
                    0L, 0L, 0L, 0L, pLeft.toLong(), pRight.toLong()
                ).reshape(3, 2))
                xIn = sd.nn.pad("${opName}_pad", xIn, padSpec, PadMode.CONSTANT, 0.0)
            }
            // ONNX [C_out, C_in/group, kW] -> SameDiff Conv1D [kW, C_in/group, C_out]
            val wPerm = sd.permute("${opName}_wperm", wFloat, 2, 1, 0)
            val config = Conv1DConfig.builder()
                .k(kW.toLong())
                .s(strides.getOrElse(0) { 1 }.toLong())
                .p(if (isSame || explicitAsym) 0L else pLeft.toLong())
                .d(dilations.getOrElse(0) { 1 }.toLong())
                .paddingMode(paddingMode)
                .dataFormat("NCW")
                .build()
            if (group == 1) {
                sd.cnn.conv1d("${opName}_conv1d", xIn, wPerm, config)
            } else {
                val xGroups = sd.split(xIn, group, 1)
                val wGroups = sd.split(wPerm, group, 2)
                val outs = (0 until group).map { g -> sd.cnn.conv1d("${opName}_conv1d_g$g", xGroups[g], wGroups[g], config) }
                sd.concat("${opName}_gcat", 1, *outs.toTypedArray())
            }
        } else {
            val strides = getIntList(attributes, "strides", listOf(1, 1))
            val dilations = getIntList(attributes, "dilations", listOf(1, 1))
            val pads = getIntList(attributes, "pads", listOf(0, 0, 0, 0))
            val pTop = pads.getOrElse(0) { 0 }
            val pLeft = pads.getOrElse(1) { 0 }
            val pBottom = pads.getOrElse(2) { pTop }
            val pRight = pads.getOrElse(3) { pLeft }
            val kH = if (kernelShape.isNotEmpty()) kernelShape[0] else wShape?.get(2)?.toInt() ?: 1
            val kW = if (kernelShape.size > 1) kernelShape[1] else wShape?.get(3)?.toInt() ?: 1

            var xIn = xFloat
            val explicitAsym = !isSame && (pTop != pBottom || pLeft != pRight)
            if (explicitAsym) {
                val padSpec = sd.constant(Nd4j.createFromArray(
                    0L, 0L, 0L, 0L, pTop.toLong(), pBottom.toLong(), pLeft.toLong(), pRight.toLong()
                ).reshape(4, 2))
                xIn = sd.nn.pad("${opName}_pad", xIn, padSpec, PadMode.CONSTANT, 0.0)
            }
            // ONNX [C_out, C_in/group, kH, kW] -> SameDiff YXIO [kH, kW, C_in/group, C_out]
            val wPerm = sd.permute("${opName}_wperm", wFloat, 2, 3, 1, 0)
            val config = Conv2DConfig.builder()
                .kH(kH.toLong())
                .kW(kW.toLong())
                .sH(strides.getOrElse(0) { 1 }.toLong())
                .sW(strides.getOrElse(1) { 1 }.toLong())
                .pH(if (isSame || explicitAsym) 0L else pTop.toLong())
                .pW(if (isSame || explicitAsym) 0L else pLeft.toLong())
                .dH(dilations.getOrElse(0) { 1 }.toLong())
                .dW(dilations.getOrElse(1) { 1 }.toLong())
                .paddingMode(paddingMode)
                .dataFormat("NCHW")
                .weightsFormat(WeightsFormat.YXIO)
                .build()
            if (group == 1) {
                sd.cnn.conv2d("${opName}_conv", xIn, wPerm, config)
            } else {
                val xGroups = sd.split(xIn, group, 1)
                val wGroups = sd.split(wPerm, group, 3)
                val outs = (0 until group).map { g -> sd.cnn.conv2d("${opName}_conv_g$g", xGroups[g], wGroups[g], config) }
                sd.concat("${opName}_gcat", 1, *outs.toTypedArray())
            }
        }

        val output = sd.math.round("${opName}_round", convResult).castTo(DataType.INT32).rename(outputNames[0])
        return mapOf(outputNames[0] to listOf(output))
    }

    private fun getIntList(attributes: Map<String, Any>, key: String, default: List<Int>): List<Int> {
        val value = attributes[key] ?: return default
        return when (value) {
            is List<*> -> value.map { (it as Number).toInt() }
            is LongArray -> value.map { it.toInt() }
            is IntArray -> value.toList()
            else -> default
        }
    }
}
