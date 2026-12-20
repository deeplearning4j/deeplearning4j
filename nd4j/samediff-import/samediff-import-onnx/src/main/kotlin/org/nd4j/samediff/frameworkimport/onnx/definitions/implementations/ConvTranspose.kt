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

import org.nd4j.autodiff.samediff.SDIndex
import org.nd4j.autodiff.samediff.SDVariable
import org.nd4j.autodiff.samediff.SameDiff
import org.nd4j.autodiff.samediff.internal.SameDiffOp
import org.nd4j.enums.PadMode
import org.nd4j.enums.WeightsFormat
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of ONNX ConvTranspose operation (1D and 2D).
 *
 * ONNX ConvTranspose spec: https://github.com/onnx/onnx/blob/main/docs/Operators.md#ConvTranspose
 *
 * Inputs:
 * - X: Input tensor of shape [N, C_in, L] (1D) or [N, C_in, H, W] (2D)
 * - W: Weight tensor of shape [C_in, C_out/group, kW] (1D) or [C_in, C_out/group, kH, kW] (2D)
 * - B: Optional bias tensor of shape [C_out]
 *
 * Supports group == 1, depthwise (group == C_in via vectorized depthwise_conv2d), general grouped
 * transposed convolution, symmetric/asymmetric pads, dilations, and output_padding on dynamic lengths.
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["ConvTranspose"], frameworkName = "onnx")
class ConvTranspose : PreImportHook {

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

        val input = sd.getVariable(op.inputsToOp[0])
        val origWeights = sd.getVariable(op.inputsToOp[1])
        val bias = if (op.inputsToOp.size > 2 && op.inputsToOp[2].isNotEmpty()) sd.getVariable(op.inputsToOp[2]) else null

        val kernelShape = getIntList(attributes, "kernel_shape", listOf())
        val origWeightsShape = origWeights.shape
        val spatialDims = when {
            origWeightsShape != null && origWeightsShape.size >= 3 -> origWeightsShape.size - 2
            kernelShape.isNotEmpty() -> kernelShape.size
            else -> throw IllegalStateException("ConvTranspose ($opName) requires weights shape or kernel_shape attribute")
        }

        val autoPad = attributes.getOrDefault("auto_pad", "NOTSET") as? String ?: "NOTSET"
        val group = (attributes.getOrDefault("group", 1L) as Number).toInt()
        val isSameMode = autoPad == "SAME_UPPER" || autoPad == "SAME_LOWER"

        val output = when (spatialDims) {
            1 -> import1D(sd, opName, outputNames[0], input, origWeights, origWeightsShape, bias,
                attributes, kernelShape, group, isSameMode)
            2 -> import2D(sd, opName, outputNames[0], input, origWeights, origWeightsShape, bias,
                attributes, kernelShape, group, isSameMode)
            else -> throw UnsupportedOperationException("ConvTranspose ($opName): unsupported spatial rank $spatialDims")
        }

        return mapOf(outputNames[0] to listOf(output))
    }

    private fun import1D(
        sd: SameDiff,
        opName: String,
        outputName: String,
        input: SDVariable,
        origWeights: SDVariable,
        origWeightsShape: LongArray?,
        bias: SDVariable?,
        attributes: Map<String, Any>,
        kernelShape: List<Int>,
        group: Int,
        isSameMode: Boolean
    ): SDVariable {
        val strides = getIntList(attributes, "strides", listOf(1))
        val sW = strides.getOrElse(0) { 1 }
        val dilations = getIntList(attributes, "dilations", listOf(1))
        val dW = dilations.getOrElse(0) { 1 }
        val pads = getIntList(attributes, "pads", listOf(0, 0))
        val pBegin = pads.getOrElse(0) { 0 }
        val pEnd = pads.getOrElse(1) { pBegin }
        val outputPadding = getIntList(attributes, "output_padding", listOf(0))
        val outPad = outputPadding.getOrElse(0) { 0 }
        val kW = if (kernelShape.isNotEmpty()) kernelShape[0]
            else origWeightsShape?.get(2)?.toInt()
                ?: throw IllegalStateException("ConvTranspose1D ($opName) missing kernel width")

        val isDepthwise = group > 1 && origWeightsShape != null && group.toLong() == origWeightsShape[0]
        // Fuse 1D bias directly into deconv2d whenever no trailing zero-padding is added after deconv2d
        // (rightPad = max(0, outPad - pEnd) == 0). Eliminates a full-tensor [1, C, T_audio] broadcast add
        // on CPU and Vulkan and activates libnd4j's fused-bias deconv1d col2im kernel.
        val canFuseBias1D = bias != null && !isDepthwise && group == 1 &&
            (isSameMode || (pBegin == pEnd && outPad == 0) || outPad <= pEnd)

        val rawOut3d: SDVariable = when {
            isDepthwise -> runDepthwise1D(sd, opName, input, origWeights, kW, sW, dW, pBegin, pEnd, outPad)
            group == 1 -> runStandard1D(
                sd, opName, input, origWeights, if (canFuseBias1D) bias else null,
                kW, sW, dW, pBegin, pEnd, outPad, isSameMode
            )
            else -> {
                val xGroups = sd.split(input, group, 1)
                val wGroups = sd.split(origWeights, group, 0)
                val outGroups = (0 until group).map { g ->
                    runStandard1D(sd, "${opName}_g$g", xGroups[g], wGroups[g], null, kW, sW, dW, pBegin, pEnd, outPad, isSameMode)
                }
                sd.concat("${opName}_gcat", 1, *outGroups.toTypedArray())
            }
        }

        return if (bias != null && !canFuseBias1D) {
            val biasReshaped = sd.reshape("${opName}_biasReshaped", bias, 1, -1, 1)
            sd.math.add(outputName, rawOut3d, biasReshaped)
        } else {
            sd.updateVariableNameAndReference(rawOut3d, outputName)
        }
    }

    private fun runStandard1D(
        sd: SameDiff,
        opName: String,
        input: SDVariable,
        origWeights: SDVariable,
        bias: SDVariable?,
        kW: Int,
        sW: Int,
        dW: Int,
        pBegin: Int,
        pEnd: Int,
        outPad: Int,
        isSameMode: Boolean
    ): SDVariable {
        // Lift [N, C_in, L] -> [N, C_in, 1, L] and [C_in, C_out, kW] -> [1, kW, C_out, C_in] (YXIO)
        val in4d = sd.expandDims("${opName}_in4d", input, 2)
        val w4d = sd.expandDims("${opName}_w4d", origWeights, 2)
        val weightsPerm = sd.permute("${opName}_weightsPerm", w4d, 2, 3, 1, 0)

        val directPad = !isSameMode && pBegin == pEnd && outPad == 0
        val config = DeConv2DConfig.builder()
            .kH(1L)
            .kW(kW.toLong())
            .sH(1L)
            .sW(sW.toLong())
            .pH(0L)
            .pW(if (directPad) pBegin.toLong() else 0L)
            .dH(1L)
            .dW(dW.toLong())
            .isSameMode(isSameMode)
            .dataFormat("NCHW")
            .build()

        val deconv4d = if (bias != null) {
            sd.cnn.deconv2d("${opName}_deconv", in4d, weightsPerm, bias, config)
        } else {
            sd.cnn.deconv2d("${opName}_deconv", in4d, weightsPerm, config)
        }
        var out3d = sd.squeeze("${opName}_sq", deconv4d, 2)

        if (!isSameMode && !directPad) {
            out3d = cropAndPad1D(sd, opName, out3d, pBegin, pEnd, outPad)
        }
        return out3d
    }

    /**
     * Vectorized depthwise ConvTranspose1d (group == C_in):
     * Zero-inserts (sW - 1) zeros along the length axis, pads by (kW - 1)*dW minus ONNX pads,
     * and executes a single depthwise_conv2d with reversed kernel across all channels at once.
     */
    private fun runDepthwise1D(
        sd: SameDiff,
        opName: String,
        input: SDVariable,
        origWeights: SDVariable,
        kW: Int,
        sW: Int,
        dW: Int,
        pBegin: Int,
        pEnd: Int,
        outPad: Int
    ): SDVariable {
        val inShape = sd.shape("${opName}_inShape", input)
        val batchDim = inShape.get(SDIndex.point(0)).reshape(1)
        val chanDim = inShape.get(SDIndex.point(1)).reshape(1)
        val lenDim = inShape.get(SDIndex.point(2)).reshape(1)

        val xUp: SDVariable = if (sW > 1) {
            val x4 = sd.expandDims("${opName}_xexp", input, 3) // [N, C, L, 1]
            val stridePad = sd.constant(Nd4j.createFromArray(
                0L, 0L, 0L, 0L, 0L, 0L, 0L, (sW - 1).toLong()
            ).reshape(4, 2))
            val xZeroed = sd.nn.pad("${opName}_xzero", x4, stridePad, PadMode.CONSTANT, 0.0) // [N, C, L, sW]
            val upFullLen = lenDim.mul(sd.constant(sW.toLong()))
            val flatShape = sd.concat("${opName}_flatShape", 0, batchDim, chanDim, upFullLen)
            val xFlat = sd.reshape("${opName}_xflat", xZeroed, flatShape) // [N, C, L*sW]
            val targetLen = upFullLen.sub(sd.constant((sW - 1).toLong())) // (L - 1)*sW + 1
            val sliceBegin = sd.constant(Nd4j.createFromArray(0L, 0L, 0L))
            val sliceSize = sd.concat("${opName}_upSize", 0, batchDim, chanDim, targetLen)
            sd.slice("${opName}_xup", xFlat, sliceBegin, sliceSize)
        } else {
            input
        }

        val fullMargin = (kW - 1) * dW
        val effPadLeft = maxOf(0, fullMargin - pBegin)
        val cropLeft = maxOf(0, pBegin - fullMargin)
        val effPadRight = maxOf(0, fullMargin - pEnd + outPad)
        val cropRight = maxOf(0, pEnd - outPad - fullMargin)

        val xPadded = if (effPadLeft > 0 || effPadRight > 0) {
            val padSpec = sd.constant(Nd4j.createFromArray(
                0L, 0L, 0L, 0L, effPadLeft.toLong(), effPadRight.toLong()
            ).reshape(3, 2))
            sd.nn.pad("${opName}_xpad", xUp, padSpec, PadMode.CONSTANT, 0.0)
        } else {
            xUp
        }

        // Reverse weights along kW axis: [C_in, mC, kW] -> [1, kW, C_in, mC] (YXIO for depthwise_conv2d)
        val wRev = sd.reverse("${opName}_wrev", origWeights, 2)
        val w4d = sd.expandDims("${opName}_w4d", wRev, 2) // [C_in, mC, 1, kW]
        val wYxio = sd.permute("${opName}_wyxio", w4d, 2, 3, 0, 1) // [1, kW, C_in, mC]

        val x4d = sd.expandDims("${opName}_x4d", xPadded, 2) // [N, C_in, 1, L_pad]
        val dwConfig = Conv2DConfig.builder()
            .kH(1L)
            .kW(kW.toLong())
            .sH(1L)
            .sW(1L)
            .pH(0L)
            .pW(0L)
            .dH(1L)
            .dW(dW.toLong())
            .paddingMode(PaddingMode.VALID)
            .dataFormat("NCHW")
            .weightsFormat(WeightsFormat.YXIO)
            .build()

        val conv4d = sd.cnn.depthWiseConv2d("${opName}_dw", x4d, wYxio, dwConfig)
        var out3d = sd.squeeze("${opName}_sq", conv4d, 2)

        if (cropLeft > 0 || cropRight > 0) {
            val outShape = sd.shape("${opName}_outShape", out3d)
            val oN = outShape.get(SDIndex.point(0)).reshape(1)
            val oC = outShape.get(SDIndex.point(1)).reshape(1)
            val oL = outShape.get(SDIndex.point(2)).reshape(1)
            val newL = oL.sub(sd.constant((cropLeft + cropRight).toLong()))
            val begin = sd.constant(Nd4j.createFromArray(0L, 0L, cropLeft.toLong()))
            val size = sd.concat("${opName}_cropSize", 0, oN, oC, newL)
            out3d = sd.slice("${opName}_crop", out3d, begin, size)
        }
        return out3d
    }

    private fun cropAndPad1D(
        sd: SameDiff,
        opName: String,
        tensor: SDVariable,
        pBegin: Int,
        pEnd: Int,
        outPad: Int
    ): SDVariable {
        val rightCrop = maxOf(0, pEnd - outPad)
        val rightPad = maxOf(0, outPad - pEnd)
        var current = tensor

        if (pBegin > 0 || rightCrop > 0) {
            val curShape = sd.shape("${opName}_curShape", current)
            val nDim = curShape.get(SDIndex.point(0)).reshape(1)
            val cDim = curShape.get(SDIndex.point(1)).reshape(1)
            val lDim = curShape.get(SDIndex.point(2)).reshape(1)
            val newL = lDim.sub(sd.constant((pBegin + rightCrop).toLong()))
            val begin = sd.constant(Nd4j.createFromArray(0L, 0L, pBegin.toLong()))
            val size = sd.concat("${opName}_sliceSize", 0, nDim, cDim, newL)
            current = sd.slice("${opName}_slice", current, begin, size)
        }
        if (rightPad > 0) {
            val padSpec = sd.constant(Nd4j.createFromArray(
                0L, 0L, 0L, 0L, 0L, rightPad.toLong()
            ).reshape(3, 2))
            current = sd.nn.pad("${opName}_outpad", current, padSpec, PadMode.CONSTANT, 0.0)
        }
        return current
    }

    private fun import2D(
        sd: SameDiff,
        opName: String,
        outputName: String,
        input: SDVariable,
        origWeights: SDVariable,
        origWeightsShape: LongArray?,
        bias: SDVariable?,
        attributes: Map<String, Any>,
        kernelShape: List<Int>,
        group: Int,
        isSameMode: Boolean
    ): SDVariable {
        val strides = getIntList(attributes, "strides", listOf(1, 1))
        val sH = strides.getOrElse(0) { 1 }
        val sW = strides.getOrElse(1) { 1 }
        val dilations = getIntList(attributes, "dilations", listOf(1, 1))
        val dH = dilations.getOrElse(0) { 1 }
        val dW = dilations.getOrElse(1) { 1 }
        val pads = getIntList(attributes, "pads", listOf(0, 0, 0, 0))
        val pTop = pads.getOrElse(0) { 0 }
        val pLeft = pads.getOrElse(1) { 0 }
        val pBottom = pads.getOrElse(2) { pTop }
        val pRight = pads.getOrElse(3) { pLeft }
        val outputPadding = getIntList(attributes, "output_padding", listOf(0, 0))
        val outPadH = outputPadding.getOrElse(0) { 0 }
        val outPadW = outputPadding.getOrElse(1) { 0 }
        val kH = if (kernelShape.isNotEmpty()) kernelShape[0]
            else origWeightsShape?.get(2)?.toInt()
                ?: throw IllegalStateException("ConvTranspose2D ($opName) missing kH")
        val kW = if (kernelShape.size > 1) kernelShape[1]
            else origWeightsShape?.get(3)?.toInt()
                ?: throw IllegalStateException("ConvTranspose2D ($opName) missing kW")

        val directPad = !isSameMode && pTop == pBottom && pLeft == pRight && outPadH == 0 && outPadW == 0
        val canFuseBias2D = bias != null && group == 1 &&
            (isSameMode || directPad || (outPadH <= pBottom && outPadW <= pRight))

        val runGroup = { tag: String, xIn: SDVariable, wIn: SDVariable, groupBias: SDVariable? ->
            val weights = sd.permute("${tag}_weightsPerm", wIn, 2, 3, 1, 0)
            val config = DeConv2DConfig.builder()
                .kH(kH.toLong())
                .kW(kW.toLong())
                .sH(sH.toLong())
                .sW(sW.toLong())
                .pH(if (directPad) pTop.toLong() else 0L)
                .pW(if (directPad) pLeft.toLong() else 0L)
                .dH(dH.toLong())
                .dW(dW.toLong())
                .isSameMode(isSameMode)
                .dataFormat("NCHW")
                .build()
            var out = if (groupBias != null) {
                sd.cnn.deconv2d("${tag}_deconv", xIn, weights, groupBias, config)
            } else {
                sd.cnn.deconv2d("${tag}_deconv", xIn, weights, config)
            }
            if (!isSameMode && !directPad) {
                val cropBottom = maxOf(0, pBottom - outPadH)
                val cropRight = maxOf(0, pRight - outPadW)
                val padBottom = maxOf(0, outPadH - pBottom)
                val padRight = maxOf(0, outPadW - pRight)
                if (pTop > 0 || pLeft > 0 || cropBottom > 0 || cropRight > 0) {
                    val s = sd.shape("${tag}_os", out)
                    val nD = s.get(SDIndex.point(0)).reshape(1)
                    val cD = s.get(SDIndex.point(1)).reshape(1)
                    val hD = s.get(SDIndex.point(2)).reshape(1).sub(sd.constant((pTop + cropBottom).toLong()))
                    val wD = s.get(SDIndex.point(3)).reshape(1).sub(sd.constant((pLeft + cropRight).toLong()))
                    val begin = sd.constant(Nd4j.createFromArray(0L, 0L, pTop.toLong(), pLeft.toLong()))
                    val size = sd.concat("${tag}_sz", 0, nD, cD, hD, wD)
                    out = sd.slice("${tag}_sl", out, begin, size)
                }
                if (padBottom > 0 || padRight > 0) {
                    val padSpec = sd.constant(Nd4j.createFromArray(
                        0L, 0L, 0L, 0L, 0L, padBottom.toLong(), 0L, padRight.toLong()
                    ).reshape(4, 2))
                    out = sd.nn.pad("${tag}_op", out, padSpec, PadMode.CONSTANT, 0.0)
                }
            }
            out
        }

        val deconv = if (group == 1) {
            runGroup(opName, input, origWeights, if (canFuseBias2D) bias else null)
        } else {
            val xGroups = sd.split(input, group, 1)
            val wGroups = sd.split(origWeights, group, 0)
            val outs = (0 until group).map { g -> runGroup("${opName}_g$g", xGroups[g], wGroups[g], null) }
            sd.concat("${opName}_gcat", 1, *outs.toTypedArray())
        }

        return if (bias != null && !canFuseBias2D) {
            val biasReshaped = sd.reshape("${opName}_biasReshaped", bias, 1, -1, 1, 1)
            sd.math.add(outputName, deconv, biasReshaped)
        } else {
            sd.updateVariableNameAndReference(deconv, outputName)
        }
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
