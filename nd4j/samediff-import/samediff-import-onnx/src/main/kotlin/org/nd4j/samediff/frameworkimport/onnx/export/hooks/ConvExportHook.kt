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
package org.nd4j.samediff.frameworkimport.onnx.export.hooks

import onnx.Onnx
import org.nd4j.autodiff.samediff.SameDiff
import org.nd4j.autodiff.samediff.internal.SameDiffOp
import org.nd4j.linalg.api.ops.DynamicCustomOp
import org.nd4j.samediff.frameworkimport.onnx.*
import org.nd4j.samediff.frameworkimport.onnx.export.ExportHookRule
import org.nd4j.samediff.frameworkimport.onnx.export.OnnxExportConfig
import org.nd4j.samediff.frameworkimport.onnx.export.PostExportHook
import org.nd4j.samediff.frameworkimport.onnx.export.exportIntAttribute
import org.nd4j.samediff.frameworkimport.onnx.export.exportIntsAttribute
import org.nd4j.samediff.frameworkimport.onnx.export.exportIntTensor
import org.nd4j.samediff.frameworkimport.onnx.export.exportTensorName
import org.nd4j.samediff.frameworkimport.onnx.export.exportTranspose
import org.slf4j.LoggerFactory

/**
 * Post-export hook for convolution operations.
 *
 * Handles:
 * - Weight format conversion to ONNX OI-spatial and channels-last activation conversion to channels-first
 * - Proper attribute mapping for kernel_shape, strides, pads, dilations
 * - Group convolution handling
 * - Auto padding conversion
 *
 * @author Adam Gibson
 */
@ExportHookRule("conv2d", "conv3d", "conv3dnew", "depthwise_conv2d")
class ConvExportHook : PostExportHook {

    private val logger = LoggerFactory.getLogger(ConvExportHook::class.java)

    private val supportedOps = setOf("conv2d", "conv3d", "conv3dnew", "depthwise_conv2d")

    override fun canHandle(opName: String): Boolean {
        return opName in supportedOps
    }

    override fun export(
        sd: SameDiff,
        op: SameDiffOp,
        graphBuilder: Onnx.GraphProto.Builder,
        config: OnnxExportConfig
    ): List<Onnx.NodeProto> {
        val opName = op.op.opName()
        val dynamicOp = op.op as? DynamicCustomOp
            ?: throw IllegalArgumentException("Expected DynamicCustomOp for conv operation")

        val iArgs = dynamicOp.iArgs()
        val inputs = op.inputsToOp ?: emptyList()
        val outputs = op.outputsOfOp ?: emptyList()

        // Conv3D.opName() is conv3dnew; the layout and weight-format flags are optional in native ops.
        val spatialRank = if (opName == "conv3d" || opName == "conv3dnew") 3 else 2
        require(iArgs.size >= 4 * spatialRank + 1 && inputs.size in 2..3 && outputs.size == 1) {
            "Invalid convolution export arguments for '${op.name}'"
        }
        val kernel = iArgs.take(spatialRank)
        val strides = iArgs.drop(spatialRank).take(spatialRank)
        val pads = iArgs.drop(2 * spatialRank).take(spatialRank)
        val dilations = iArgs.drop(3 * spatialRank).take(spatialRank)
        require(strides.all { it > 0 } && dilations.all { it > 0 } && pads.all { it >= 0 }) {
            "Invalid convolution strides, dilations or pads for '${op.name}'"
        }
        val padding = iArgs[4 * spatialRank]
        require(padding == 0L || padding == 1L) { "ONNX Conv cannot encode padding mode $padding" }
        // Both Java Conv2D and Conv3D emit 0 for channels-first, 1 for channels-last.
        val channelsLast = iArgs.getOrElse(4 * spatialRank + 1) { 0L } != 0L
        val toChannelsFirst = listOf(0L, (spatialRank + 1).toLong()) + (1..spatialRank).map { it.toLong() }
        val toChannelsLast = listOf(0L) + (2..spatialRank + 1).map { it.toLong() } + listOf(1L)
        val nodes = mutableListOf<Onnx.NodeProto>()
        var x = inputs[0]
        if (channelsLast) {
            x = exportTensorName(sd, graphBuilder, "${op.name}_onnx_input")
            nodes.add(exportTranspose(inputs[0], x, toChannelsFirst))
        }

        var w = inputs[1]
        var groups = 1L
        val depthwise = opName == "depthwise_conv2d"
        // Java depthwise/Conv3D use format 0 by default, but imported DynamicCustomOps can
        // supply the native optional format flag too. Never freeze runtime W to convert it.
        val weightFormat = iArgs.getOrElse(4 * spatialRank + 2) { 0L }
        require(weightFormat in 0L..2L) { "Unknown convolution weight format $weightFormat" }
        val weightPermutation = when {
            depthwise && weightFormat == 0L -> listOf(2L, 3L, 0L, 1L)
            depthwise && weightFormat == 1L -> listOf(1L, 0L, 2L, 3L)
            depthwise -> listOf(3L, 0L, 1L, 2L)
            weightFormat == 0L -> listOf((spatialRank + 1).toLong(), spatialRank.toLong()) +
                (0 until spatialRank).map { it.toLong() }
            weightFormat == 1L -> emptyList()
            weightFormat == 2L -> listOf(0L, (spatialRank + 1).toLong()) +
                (1..spatialRank).map { it.toLong() }
            else -> throw IllegalArgumentException("Unknown convolution weight format $weightFormat")
        }
        if (weightPermutation.isNotEmpty()) {
            w = exportTensorName(sd, graphBuilder, "${op.name}_onnx_weights")
            nodes.add(exportTranspose(inputs[1], w, weightPermutation))
        }
        if (depthwise) {
            val shape = sd.getVariable(inputs[1]).shape
            val channelIndex = when (weightFormat) { 0L -> 2; 1L -> 1; else -> 3 }
            val inputShape = sd.getVariable(inputs[0]).shape
            val weightChannels = shape?.takeIf { it.size == 4 }?.get(channelIndex) ?: -1L
            val inputChannels = inputShape?.takeIf { it.size == 4 }?.get(if (channelsLast) 3 else 1) ?: -1L
            groups = if (weightChannels > 0) weightChannels else inputChannels
            require(groups > 0 && (weightChannels <= 0 || inputChannels <= 0 || weightChannels == inputChannels)) {
                "Depthwise Conv '${op.name}' needs known input channels to encode ONNX's static group attribute"
            }
            val shapeName = exportTensorName(sd, graphBuilder, "${op.name}_onnx_weight_shape")
            // W is now [iC,multiplier,kH,kW]. Copy its spatial dimensions at runtime;
            // flattening iC then multiplier preserves native output-channel ordering.
            graphBuilder.addInitializer(exportIntTensor(shapeName, listOf(-1L, 1L, 0L, 0L)))
            val reshaped = exportTensorName(sd, graphBuilder, "${op.name}_onnx_grouped_weights")
            nodes.add(Onnx.NodeProto.newBuilder().setName("${reshaped}_reshape").setOpType("Reshape")
                .addInput(w).addInput(shapeName).addOutput(reshaped).build())
            w = reshaped
        }

        val y = if (channelsLast) exportTensorName(sd, graphBuilder, "${op.name}_onnx_output") else outputs[0]
        val nodeBuilder = Onnx.NodeProto.newBuilder().setName(op.name).setOpType("Conv")
            .addInput(x).addInput(w).addOutput(y)
            .addAttribute(exportIntsAttribute("strides", strides))
            .addAttribute(exportIntsAttribute("dilations", dilations))
            .addAttribute(exportIntAttribute("group", groups))
        if (inputs.size == 3) {
            val biasShape = sd.getVariable(inputs[2]).shape
            require(biasShape == null || biasShape.size <= 2) { "Invalid Conv bias rank for '${op.name}'" }
            // Native addBias accepts rank <= 2; ONNX Conv requires a vector. Keep B's
            // original initializer/input edge and reshape it instead of materializing a copy.
            if (biasShape == null || biasShape.size != 1) {
                val shapeName = exportTensorName(sd, graphBuilder, "${op.name}_onnx_bias_shape")
                graphBuilder.addInitializer(exportIntTensor(shapeName, listOf(-1L)))
                val bias = exportTensorName(sd, graphBuilder, "${op.name}_onnx_bias")
                nodes.add(Onnx.NodeProto.newBuilder().setName("${bias}_reshape").setOpType("Reshape")
                    .addInput(inputs[2]).addInput(shapeName).addOutput(bias).build())
                nodeBuilder.addInput(bias)
            } else nodeBuilder.addInput(inputs[2])
        }
        // -1 kernels are inferred from W by ONNX, just as the Java configs allow.
        if (kernel.all { it > 0 }) nodeBuilder.addAttribute(exportIntsAttribute("kernel_shape", kernel))
        if (padding == 1L) {
            nodeBuilder.addAttribute(AttributeProto {
                name = "auto_pad"
                s = byteString("SAME_UPPER")
                type = Onnx.AttributeProto.AttributeType.STRING
            })
        } else {
            nodeBuilder.addAttribute(exportIntsAttribute("pads", pads + pads))
        }
        nodes.add(nodeBuilder.build())
        if (channelsLast) nodes.add(exportTranspose(y, outputs[0], toChannelsLast))
        return nodes
    }

    override fun getInitializers(sd: SameDiff, op: SameDiffOp): List<Onnx.TensorProto> {
        // W is transformed by graph nodes, so placeholder/trainable weights remain live inputs.
        return emptyList()
    }

    override fun priority(): Int = 10
}
