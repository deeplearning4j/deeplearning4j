/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.samediff.frameworkimport.onnx.export.hooks

import onnx.Onnx
import org.nd4j.autodiff.samediff.SameDiff
import org.nd4j.autodiff.samediff.internal.SameDiffOp
import org.nd4j.linalg.api.ops.DynamicCustomOp
import org.nd4j.samediff.frameworkimport.onnx.export.*

/** Reverse the import LRN layout/window/alpha conversion; native lrn's channel axis is last. */
@ExportHookRule("lrn")
class LrnExportHook : PostExportHook {
    override fun canHandle(opName: String) = opName == "lrn"

    override fun export(sd: SameDiff, op: SameDiffOp, graphBuilder: Onnx.GraphProto.Builder,
                        config: OnnxExportConfig): List<Onnx.NodeProto> {
        val function = op.op as DynamicCustomOp
        val ints = function.iArgs()
        val floats = function.tArgs()
        require(ints.size in 1..2 && floats.size == 3 && op.inputsToOp.size == 1 && op.outputsOfOp.size == 1) {
            "Invalid lrn export arguments for '${op.name}'"
        }
        val before = ints[0]
        val after = ints.getOrElse(1) { before }
        val size = before + after + 1L
        require(before >= 0 && after >= 0 && size in 1L..Int.MAX_VALUE.toLong() &&
            before == (size - 1L) / 2L && after == size / 2L) {
            "LRN '${op.name}' window ($before,$after) cannot be represented by ONNX size"
        }
        val input = op.inputsToOp[0]
        val output = op.outputsOfOp[0]
        val x = exportTensorName(sd, graphBuilder, "${op.name}_onnx_input")
        val y = exportTensorName(sd, graphBuilder, "${op.name}_onnx_output")
        val node = Onnx.NodeProto.newBuilder().setName(op.name).setOpType("LRN").addInput(x).addOutput(y)
            .addAttribute(exportIntAttribute("size", size))
            .addAttribute(exportFloatAttribute("bias", floats[0]))
            .addAttribute(exportFloatAttribute("alpha", floats[1] * size))
            .addAttribute(exportFloatAttribute("beta", floats[2])).build()
        return listOf(exportTranspose(input, x, listOf(0L, 3L, 1L, 2L)), node,
            exportTranspose(y, output, listOf(0L, 2L, 3L, 1L)))
    }

    override fun priority() = 10
}
