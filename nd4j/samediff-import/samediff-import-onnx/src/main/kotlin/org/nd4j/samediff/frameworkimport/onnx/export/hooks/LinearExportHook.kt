/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.samediff.frameworkimport.onnx.export.hooks

import onnx.Onnx
import org.nd4j.autodiff.samediff.SameDiff
import org.nd4j.autodiff.samediff.internal.SameDiffOp
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ops.DynamicCustomOp
import org.nd4j.samediff.frameworkimport.onnx.export.*

/** Rank-two xw_plus_b: (op(X) * op(W) + rowBias), optionally transposed as a whole. */
@ExportHookRule("xw_plus_b")
class LinearExportHook : PostExportHook {
    override fun canHandle(opName: String) = opName == "xw_plus_b"

    override fun export(sd: SameDiff, op: SameDiffOp, graphBuilder: Onnx.GraphProto.Builder,
                        config: OnnxExportConfig): List<Onnx.NodeProto> {
        val function = op.op as? DynamicCustomOp
            ?: throw IllegalArgumentException("Expected DynamicCustomOp for linear '${op.name}'")
        val inputs = op.inputsToOp ?: emptyList()
        val outputs = op.outputsOfOp ?: emptyList()
        val ints = function.iArgs()
        require(inputs.size == 3 && outputs.size == 1 && ints.size <= 3 &&
            function.tArgs().isEmpty() && function.bArgs().isEmpty() && function.dArgs().isEmpty()) {
            "Invalid xw_plus_b export arguments for '${op.name}': expected X, W, B and up to three integer flags"
        }
        // Native xw_plus_b tests == 1, not != 0; absent flags are false.
        val transA = ints.getOrElse(0) { 0L } == 1L
        val transB = ints.getOrElse(1) { 0L } == 1L
        val transC = ints.getOrElse(2) { 0L } == 1L
        val x = sd.getVariable(inputs[0])
        val w = sd.getVariable(inputs[1])
        val b = sd.getVariable(inputs[2])
        val xShape = x.shape
        val wShape = w.shape
        val bShape = b.shape
        require(xShape != null && xShape.size == 2 && wShape != null && wShape.size == 2 &&
            bShape != null && (bShape.size == 1 || (bShape.size == 2 && bShape[0] == 1L))) {
            "Linear '${op.name}' requires known rank-two X/W and row bias [N] or [1,N]"
        }
        require(xShape.none { it == 0L } && wShape.none { it == 0L } && bShape.none { it == 0L }) {
            "Linear '${op.name}' empty inputs have no fully-written native result to export"
        }
        val xK = xShape[if (transA) 0 else 1]
        val wK = wShape[if (transB) 1 else 0]
        val features = wShape[if (transB) 0 else 1]
        val biasFeatures = bShape.last()
        require(xK < 0L || wK < 0L || xK == wK) {
            "Linear '${op.name}' has incompatible contraction dimensions $xK and $wK"
        }
        // Native addiRowVector requires the entire row length, not ONNX's scalar/column/matrix broadcast.
        require(features < 0L || biasFeatures < 0L || features == biasFeatures) {
            "Linear '${op.name}' bias length $biasFeatures must equal the feature count $features"
        }
        // Native casts X and W to their pairwise result dtype, which is also the output dtype, and then the
        // bias to it. XwPlusB declares that promotion; a graph whose output disagrees was typed differently.
        val dtype = function.calculateOutputDataTypes(listOf(x.dataType(), w.dataType(), b.dataType()))[0]
        require(sd.getVariable(outputs[0]).dataType() == dtype) {
            "Linear '${op.name}' output dtype ${sd.getVariable(outputs[0]).dataType()} differs from the native " +
                "X/W promotion $dtype"
        }
        val onnxType = when (dtype) {
            DataType.FLOAT -> Onnx.TensorProto.DataType.FLOAT
            DataType.DOUBLE -> Onnx.TensorProto.DataType.DOUBLE
            DataType.HALF -> Onnx.TensorProto.DataType.FLOAT16
            DataType.BFLOAT16 -> Onnx.TensorProto.DataType.BFLOAT16
            else -> throw IllegalArgumentException("Linear '${op.name}' has unsupported Gemm dtype $dtype")
        }
        val gemmOperandTypes = setOf(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16)
        for ((role, variable) in listOf("X" to x, "W" to w, "bias" to b)) {
            val type = variable.dataType()
            require(type.isIntType || type in gemmOperandTypes) {
                "Linear '${op.name}' has unsupported $role dtype $type"
            }
        }
        val nodes = mutableListOf<Onnx.NodeProto>()
        // Gemm takes one T for A, B and C: cast every operand that is not already the promoted dtype.
        fun castToGemmType(index: Int, suffix: String): String {
            if (sd.getVariable(inputs[index]).dataType() == dtype) return inputs[index]
            val cast = exportTensorName(sd, graphBuilder, "${op.name}_onnx_$suffix")
            nodes.add(Onnx.NodeProto.newBuilder().setName("${cast}_cast").setOpType("Cast")
                .addInput(inputs[index]).addOutput(cast)
                .addAttribute(exportIntAttribute("to", onnxType.number.toLong())).build())
            return cast
        }
        val input = castToGemmType(0, "x")
        val weights = castToGemmType(1, "w")
        val bias = castToGemmType(2, "bias")
        val output = outputs[0]
        val gemmOutput = if (transC) exportTensorName(sd, graphBuilder, "${op.name}_onnx_gemm") else output
        nodes.add(Onnx.NodeProto.newBuilder().setName(op.name).setOpType("Gemm")
            .addInput(input).addInput(weights).addInput(bias).addOutput(gemmOutput)
            .addAttribute(exportIntAttribute("transA", if (transA) 1L else 0L))
            .addAttribute(exportIntAttribute("transB", if (transB) 1L else 0L))
            .addAttribute(exportFloatAttribute("alpha", 1.0))
            .addAttribute(exportFloatAttribute("beta", 1.0)).build())
        // Bias belongs to the untransposed result; Gemm has no transC attribute.
        if (transC) nodes.add(exportTranspose(gemmOutput, output, listOf(1L, 0L)))
        return nodes
    }

    override fun priority() = 10
}
