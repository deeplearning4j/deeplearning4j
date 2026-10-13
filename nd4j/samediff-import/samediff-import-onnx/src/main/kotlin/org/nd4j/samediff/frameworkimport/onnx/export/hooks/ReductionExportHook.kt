/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.samediff.frameworkimport.onnx.export.hooks

import onnx.Onnx
import org.nd4j.autodiff.samediff.SameDiff
import org.nd4j.autodiff.samediff.VariableType
import org.nd4j.autodiff.samediff.internal.SameDiffOp
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ops.BaseReduceOp
import org.nd4j.linalg.api.ops.DynamicCustomOp
import org.nd4j.samediff.frameworkimport.onnx.export.*

/** Preserve legacy BaseReduceOp dimensions/keepDims, with opset-specific axes encoding. */
@ExportHookRule("reduce_sum", "reduce_mean", "reduce_max", "reduce_min", "reduce_prod",
    "reduce_norm1", "reduce_norm2", "reduce_logsumexp")
class ReductionExportHook : PostExportHook {
    private val names = setOf("reduce_sum", "reduce_mean", "reduce_max", "reduce_min", "reduce_prod",
        "reduce_norm1", "reduce_norm2", "reduce_logsumexp")

    override fun canHandle(opName: String) = opName in names

    override fun export(sd: SameDiff, op: SameDiffOp, graphBuilder: Onnx.GraphProto.Builder,
                        config: OnnxExportConfig): List<Onnx.NodeProto> {
        val function = op.op
        val inputs = op.inputsToOp
        require(inputs.size in 1..2 && op.outputsOfOp.size == 1) { "Invalid reduction '${op.name}'" }
        val axesAsInput = function.opName() == "reduce_sum" || config.opsetVersion >= 18
        val keepDims: Boolean
        var axes: LongArray
        val noopWithEmptyAxes: Boolean
        when (function) {
            is BaseReduceOp -> {
                keepDims = function.isKeepDims
                axes = function.dimensionsArr() ?: longArrayOf()
                // InferenceSession treats an explicit empty dimensions input as an identity
                // for legacy reductions, including Norm1/Norm2.
                noopWithEmptyAxes = true
            }
            is DynamicCustomOp -> {
                // Generic reductions prefer BArg(0), then TArg(0); logsumexp reads only TArg(0).
                val floatingKeep = function.tArgs().firstOrNull()?.let { it != 0.0 } ?: false
                keepDims = if (function.opName() == "reduce_logsumexp") floatingKeep
                    else function.bArgs().firstOrNull() ?: floatingKeep
                axes = function.iArgs()
                // D7 moved the TF no-op-on-empty-axis-tensor interception out of
                // reduce_sum/reduce_max/reduce_min/reduce_prod and reduce_norm1/
                // reduce_norm2 (all of which now reduce all dimensions at the native
                // level, matching the ONNX default, with the no-op case resolved at
                // the TF import layer instead -- see reduce_sum.cpp/reduce_max.cpp/
                // reduce_min.cpp/reduce_prod.cpp). Only reduce_mean and
                // reduce_logsumexp still intercept an explicit empty axes tensor and
                // return the input unchanged (reduceMean.cpp, reduce_logsumexp.cpp).
                noopWithEmptyAxes = function.opName() in setOf("reduce_mean", "reduce_logsumexp")
            }
            else -> throw IllegalArgumentException("Unsupported reduction class ${function.javaClass.name}")
        }
        val nodes = mutableListOf<Onnx.NodeProto>()
        val inputType = sd.getVariable(inputs[0]).dataType()
        val outputType = sd.getVariable(op.outputsOfOp[0]).dataType()
        // Reduce* has one ONNX data type parameter. Do not silently export integer-to-float
        // native reducers with integer arithmetic and a contradictory floating output type.
        require(inputType == outputType) { "Reduction '${op.name}' requires matching ONNX input/output dtypes" }
        val data = inputs[0]
        fun identity(): List<Onnx.NodeProto> = nodes + Onnx.NodeProto.newBuilder().setName(op.name)
            .setOpType("Identity").addInput(data).addAllOutput(op.outputsOfOp).build()
        val node = Onnx.NodeProto.newBuilder().setName(op.name)
            .setOpType(SameDiffToOnnxOpMapper.getOnnxOpName(function.opName()))
            .addInput(data).addAllOutput(op.outputsOfOp)
            .addAttribute(exportIntAttribute("keepdims", if (keepDims) 1L else 0L))
        if (inputs.size == 2) {
            val variable = sd.getVariable(inputs[1])
            val dtype = variable.dataType()
            require(dtype.isIntType) { "Reduction axes '${inputs[1]}' must have an integer dtype" }
            val constantAxes = if (variable.variableType == VariableType.CONSTANT)
                requireNotNull(variable.arr) { "Reduction axes '${inputs[1]}' have no value" } else null
            // ONNX's compound reducers apply Abs/square/Exp even when their reduction is
            // skipped. That is NOT a native empty-axes identity. Select identity explicitly.
            val compound = function.opName() in setOf("reduce_norm1", "reduce_norm2", "reduce_logsumexp")
            if (noopWithEmptyAxes && compound && constantAxes != null && constantAxes.length() == 0L)
                return identity()
            if (axesAsInput) {
                node.addAttribute(exportIntAttribute("noop_with_empty_axes", if (noopWithEmptyAxes) 1L else 0L))
                // ONNX requires INT64 axes, regardless of the SameDiff dimension tensor dtype.
                var axesName = inputs[1]
                if (dtype != DataType.INT64) {
                    axesName = exportTensorName(sd, graphBuilder, "${op.name}_onnx_axes_int64")
                    val cast = Onnx.NodeProto.newBuilder().setName("${axesName}_cast").setOpType("Cast")
                        .addInput(inputs[1]).addOutput(axesName)
                        .addAttribute(exportIntAttribute("to", Onnx.TensorProto.DataType.INT64.number.toLong())).build()
                    nodes.add(cast)
                }
                // adjustAxis consumes scalar/multidimensional native axes too; ONNX takes a vector.
                if (variable.shape?.size != 1) {
                    val shape = exportTensorName(sd, graphBuilder, "${op.name}_onnx_axes_shape")
                    graphBuilder.addInitializer(exportIntTensor(shape, listOf(-1L)))
                    val vector = exportTensorName(sd, graphBuilder, "${op.name}_onnx_axes_vector")
                    nodes.add(Onnx.NodeProto.newBuilder().setName("${vector}_reshape").setOpType("Reshape")
                        .addInput(axesName).addInput(shape).addOutput(vector).build())
                    axesName = vector
                }
                node.addInput(axesName)
                if (noopWithEmptyAxes && compound && constantAxes == null)
                    return nodes + emptyAxesBranch(sd, op, graphBuilder, data, axesName, node.build(), outputType)
                return nodes + node.build()
            }
            require(variable.variableType == VariableType.CONSTANT) {
                "${node.opType} before opset 18 requires constant axes, not '${inputs[1]}'"
            }
            val array = requireNotNull(constantAxes)
            axes = if (array.length() == 0L) longArrayOf() else array.dup('c').data().asLong()
            if (axes.isEmpty() && noopWithEmptyAxes) {
                // Older Reduce* schemas have no noop_with_empty_axes. Preserve the explicit
                // empty-dimensions no-op, rather than changing it into a whole-array reduction.
                return identity()
            }
        }
        // The legacy whole-array sentinel is not an ONNX axis; omitted/empty axes means reduce all.
        if (inputs.size == 1 && function is BaseReduceOp &&
            axes.contentEquals(longArrayOf(Int.MAX_VALUE.toLong()))) axes = longArrayOf()
        if (axes.isNotEmpty()) {
            if (axesAsInput) {
                val axesName = exportTensorName(sd, graphBuilder, "${op.name}_onnx_axes")
                graphBuilder.addInitializer(exportIntTensor(axesName, axes.toList()))
                node.addInput(axesName)
            } else {
                node.addAttribute(exportIntsAttribute("axes", axes.toList()))
            }
        }
        return nodes + node.build()
    }

    private fun floatingTypeCode(dtype: DataType): Long = when (dtype) {
        DataType.FLOAT -> Onnx.TensorProto.DataType.FLOAT
        DataType.DOUBLE -> Onnx.TensorProto.DataType.DOUBLE
        DataType.HALF -> Onnx.TensorProto.DataType.FLOAT16
        DataType.BFLOAT16 -> Onnx.TensorProto.DataType.BFLOAT16
        else -> throw IllegalArgumentException("Reduction requires a floating output dtype, got $dtype")
    }.number.toLong()

    /** Runtime Norm/LSE empty axes need a branch; Where would evaluate an invalid reduction eagerly. */
    private fun emptyAxesBranch(sd: SameDiff, op: SameDiffOp, graph: Onnx.GraphProto.Builder,
                                data: String, axes: String, reduction: Onnx.NodeProto,
                                dtype: DataType): List<Onnx.NodeProto> {
        val size = exportTensorName(sd, graph, "${op.name}_onnx_axes_size")
        val zero = exportTensorName(sd, graph, "${op.name}_onnx_zero")
        graph.addInitializer(exportIntTensor(zero, listOf(0L)).toBuilder().clearDims().build())
        val empty = exportTensorName(sd, graph, "${op.name}_onnx_empty_axes")
        val thenOutput = exportTensorName(sd, graph, "${op.name}_onnx_when_empty")
        val elseOutput = exportTensorName(sd, graph, "${op.name}_onnx_when_nonempty")
        fun output(name: String): Onnx.ValueInfoProto = Onnx.ValueInfoProto.newBuilder().setName(name)
            .setType(Onnx.TypeProto.newBuilder().setTensorType(Onnx.TypeProto.Tensor.newBuilder()
                .setElemType(floatingTypeCode(dtype).toInt()))).build()
        // Captured data/axes are outer-scope live edges. Branch output rank may differ, so do not
        // invent a fixed rank/shape here or add branch formal inputs that If cannot supply.
        val thenGraph = Onnx.GraphProto.newBuilder().setName("${op.name}_empty_axes")
            .addNode(Onnx.NodeProto.newBuilder().setName("${thenOutput}_identity").setOpType("Identity")
                .addInput(data).addOutput(thenOutput)).addOutput(output(thenOutput)).build()
        val elseGraph = Onnx.GraphProto.newBuilder().setName("${op.name}_nonempty_axes")
            .addNode(reduction.toBuilder().clearOutput().addOutput(elseOutput))
            .addOutput(output(elseOutput)).build()
        return listOf(
            Onnx.NodeProto.newBuilder().setName("${size}_size").setOpType("Size")
                .addInput(axes).addOutput(size).build(),
            Onnx.NodeProto.newBuilder().setName("${empty}_equal").setOpType("Equal")
                .addInput(size).addInput(zero).addOutput(empty).build(),
            Onnx.NodeProto.newBuilder().setName(op.name).setOpType("If").addInput(empty)
                .addAllOutput(op.outputsOfOp)
                .addAttribute(Onnx.AttributeProto.newBuilder().setName("then_branch")
                    .setType(Onnx.AttributeProto.AttributeType.GRAPH).setG(thenGraph))
                .addAttribute(Onnx.AttributeProto.newBuilder().setName("else_branch")
                    .setType(Onnx.AttributeProto.AttributeType.GRAPH).setG(elseGraph)).build())
    }

    override fun priority() = 10
}
