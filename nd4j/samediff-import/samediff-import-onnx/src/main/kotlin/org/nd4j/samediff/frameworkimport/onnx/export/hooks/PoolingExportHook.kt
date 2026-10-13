/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.samediff.frameworkimport.onnx.export.hooks

import onnx.Onnx
import org.nd4j.autodiff.samediff.SameDiff
import org.nd4j.autodiff.samediff.internal.SameDiffOp
import org.nd4j.linalg.api.ops.DynamicCustomOp
import org.nd4j.samediff.frameworkimport.onnx.AttributeProto
import org.nd4j.samediff.frameworkimport.onnx.byteString
import org.nd4j.samediff.frameworkimport.onnx.export.*

/** Pooling2D iArgs: kernel(2), stride(2), pad(2), dilation(2), padding, divisor/extra, NHWC. */
@ExportHookRule("maxpool2d", "avgpool2d")
class PoolingExportHook : PostExportHook {
    override fun canHandle(opName: String) = opName == "maxpool2d" || opName == "avgpool2d"

    override fun export(sd: SameDiff, op: SameDiffOp, graphBuilder: Onnx.GraphProto.Builder,
                        config: OnnxExportConfig): List<Onnx.NodeProto> {
        val args = (op.op as DynamicCustomOp).iArgs()
        val average = op.op.opName() == "avgpool2d"
        // maxpool2d requires 9 IArgs; avgpool2d requires 10. Layout defaults to NCHW.
        require(args.size >= (if (average) 10 else 9) &&
            op.inputsToOp.size == 1 && op.outputsOfOp.size == 1) {
            "Invalid Pooling2D export arguments for '${op.name}'"
        }
        require(args.take(4).all { it > 0 } && args.slice(4..5).all { it >= 0 } &&
            args.slice(6..7).all { it > 0 }) { "Invalid Pooling2D kernel, stride, pad or dilation for '${op.name}'" }
        // The native divisor is IArg(9), not the Java config field (nor a BArg).
        // Other extra values do not have a portable CPU/CUDA/ONNX average-pool contract.
        require(!average || args[9] in 0L..1L) { "Invalid average-pool divisor ${args[9]} for '${op.name}'" }
        val dilation = args.slice(6..7)
        require(!average || config.opsetVersion >= 19 || dilation.all { it == 1L }) {
            "AveragePool dilation requires ONNX opset >= 19"
        }
        require(args[8] == 0L || args[8] == 1L) { "ONNX pooling cannot encode padding mode ${args[8]}" }
        val channelsLast = args.getOrElse(10) { 0L } != 0L
        val input = op.inputsToOp[0]
        val output = op.outputsOfOp[0]
        val x = if (channelsLast) exportTensorName(sd, graphBuilder, "${op.name}_onnx_input") else input
        val y = if (channelsLast) exportTensorName(sd, graphBuilder, "${op.name}_onnx_output") else output
        val node = Onnx.NodeProto.newBuilder().setName(op.name)
            .setOpType(if (average) "AveragePool" else "MaxPool").addInput(x).addOutput(y)
            .addAttribute(exportIntsAttribute("kernel_shape", args.take(2)))
            .addAttribute(exportIntsAttribute("strides", args.slice(2..3)))
            .addAttribute(exportIntAttribute("ceil_mode", 0L))
        if (!average || config.opsetVersion >= 19) node.addAttribute(exportIntsAttribute("dilations", dilation))
        if (average) node.addAttribute(exportIntAttribute("count_include_pad", args[9]))
        if (args[8] == 1L) {
            node.addAttribute(AttributeProto {
                name = "auto_pad"
                s = byteString("SAME_UPPER")
                type = Onnx.AttributeProto.AttributeType.STRING
            })
        } else {
            val pads = args.slice(4..5)
            node.addAttribute(exportIntsAttribute("pads", pads + pads))
        }
        return if (channelsLast) listOf(exportTranspose(input, x, listOf(0L, 3L, 1L, 2L)),
            node.build(), exportTranspose(y, output, listOf(0L, 2L, 3L, 1L))) else listOf(node.build())
    }

    override fun priority() = 10
}
