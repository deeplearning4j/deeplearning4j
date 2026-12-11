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

package org.nd4j.samediff.frameworkimport.tensorflow.definitions.implementations

import org.nd4j.autodiff.samediff.SDVariable
import org.nd4j.autodiff.samediff.SameDiff
import org.nd4j.autodiff.samediff.internal.SameDiffOp
import org.nd4j.linalg.api.ops.impl.reduce.same.Max
import org.nd4j.linalg.api.ops.impl.reduce.same.Min
import org.nd4j.linalg.api.ops.impl.reduce.same.Prod
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum
import org.tensorflow.framework.TensorProto

/**
 * Shared axis/keep_dims resolution for TensorFlow's Sum/Max/Min/Prod reduce ops.
 *
 * TF wires the reduction axis ("reduction_indices") as a genuine second input tensor, never
 * as an attribute, and has no `noop_with_empty_axes`-style gating attribute (contrast with
 * ONNX's ReduceSum, which does -- see samediff-import-onnx's ReduceSum.kt). In TF, an axis
 * tensor that is explicitly empty always means "reduce over zero dimensions", i.e. return the
 * input unchanged -- mathematically identical to NumPy's `sum(x, axis=())`. This is a DIFFERENT
 * condition from "no axis argument was supplied at all" (which the native libnd4j reduce ops
 * interpret as "reduce every dimension", matching NumPy's `sum(x, axis=None)`).
 *
 * Because the native `std::vector<LongType> dimensions` built from a resolved axis array cannot
 * distinguish those two cases once it's empty, we must resolve "explicit empty axis tensor ->
 * identity" HERE, at the import layer, before ever constructing a reduce_sum/max/min/prod op.
 * The native ops' own empty-dimensions handling always means "reduce all" (see ShapeUtils.cpp).
 */
private fun resolveAxis(
    sd: SameDiff,
    op: SameDiffOp,
    dynamicVariables: Map<String, GeneratedMessageV3>
): LongArray? {
    if (op.inputsToOp.size <= 1) return null

    val axisVarName = op.inputsToOp[1]

    // Already-materialized constant in the graph.
    val axisVar = sd.getVariable(axisVarName)
    if (axisVar != null && axisVar.isConstant) {
        val axisArr = sd.getArrForVarName(axisVarName)
        if (axisArr != null) {
            return LongArray(axisArr.length().toInt()) { i -> axisArr.getLong(i.toLong()) }
        }
    }

    // Constant captured in dynamicVariables (TensorProto), same pattern as ReverseV2.kt.
    val axisTensorProto = dynamicVariables[axisVarName] as? TensorProto
    if (axisTensorProto != null) {
        return when {
            axisTensorProto.int64ValCount > 0 -> axisTensorProto.int64ValList.map { it }.toLongArray()
            axisTensorProto.intValCount > 0 -> axisTensorProto.intValList.map { it.toLong() }.toLongArray()
            axisTensorProto.tensorContent.size() > 0 -> {
                val buffer = axisTensorProto.tensorContent.asReadOnlyByteBuffer()
                buffer.order(java.nio.ByteOrder.LITTLE_ENDIAN)
                when (axisTensorProto.dtype) {
                    org.tensorflow.framework.DataType.DT_INT64 -> {
                        val longBuffer = buffer.asLongBuffer()
                        LongArray(longBuffer.remaining()) { longBuffer.get() }
                    }
                    else -> {
                        val intBuffer = buffer.asIntBuffer()
                        LongArray(intBuffer.remaining()) { intBuffer.get().toLong() }
                    }
                }
            }
            else -> longArrayOf()
        }
    }

    // Fall back to a runtime-materialized value, if already present.
    val runtimeAxis = axisVar?.arr?.toLongVector()
    if (runtimeAxis != null) return runtimeAxis

    return null
}

private fun resolveKeepDims(attributes: Map<String, Any>): Boolean {
    val keepDimsAttr = attributes["keep_dims"] ?: return false
    return when (keepDimsAttr) {
        is Boolean -> keepDimsAttr
        is Number -> keepDimsAttr.toInt() != 0
        else -> false
    }
}

@PreHookRule(nodeNames = [], opNames = ["Sum"], frameworkName = "tensorflow")
class TFReduceSum : PreImportHook {
    override fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String, List<SDVariable>> {
        val data = sd.getVariable(op.inputsToOp[0])
        val keepDims = resolveKeepDims(attributes)
        val axis = resolveAxis(sd, op, dynamicVariables)
        val output = if (axis == null && op.inputsToOp.size > 1 && sd.getVariable(op.inputsToOp[1]) != null) {
            Sum(sd, data, sd.getVariable(op.inputsToOp[1]), keepDims).outputVariable().rename(outputNames[0])
        } else if (axis == null) {
            // No axis tensor at all: native "reduce all" convention.
            sd.sum(outputNames[0], data, keepDims)
        } else if (axis.isEmpty()) {
            // Explicit empty axis tensor: TF noop -- reduce zero dimensions.
            sd.identity(outputNames[0], data)
        } else {
            sd.sum(outputNames[0], data, keepDims, *axis)
        }
        return mapOf(outputNames[0] to listOf(output))
    }
}

@PreHookRule(nodeNames = [], opNames = ["Max"], frameworkName = "tensorflow")
class TFReduceMax : PreImportHook {
    override fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String, List<SDVariable>> {
        val data = sd.getVariable(op.inputsToOp[0])
        val keepDims = resolveKeepDims(attributes)
        val axis = resolveAxis(sd, op, dynamicVariables)
        val output = if (axis == null && op.inputsToOp.size > 1 && sd.getVariable(op.inputsToOp[1]) != null) {
            Max(sd, data, sd.getVariable(op.inputsToOp[1]), keepDims).outputVariable().rename(outputNames[0])
        } else if (axis == null) {
            sd.max(outputNames[0], data, keepDims)
        } else if (axis.isEmpty()) {
            sd.identity(outputNames[0], data)
        } else {
            sd.max(outputNames[0], data, keepDims, *axis)
        }
        return mapOf(outputNames[0] to listOf(output))
    }
}

@PreHookRule(nodeNames = [], opNames = ["Min"], frameworkName = "tensorflow")
class TFReduceMin : PreImportHook {
    override fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String, List<SDVariable>> {
        val data = sd.getVariable(op.inputsToOp[0])
        val keepDims = resolveKeepDims(attributes)
        val axis = resolveAxis(sd, op, dynamicVariables)
        val output = if (axis == null && op.inputsToOp.size > 1 && sd.getVariable(op.inputsToOp[1]) != null) {
            Min(sd, data, sd.getVariable(op.inputsToOp[1]), keepDims).outputVariable().rename(outputNames[0])
        } else if (axis == null) {
            sd.min(outputNames[0], data, keepDims)
        } else if (axis.isEmpty()) {
            sd.identity(outputNames[0], data)
        } else {
            sd.min(outputNames[0], data, keepDims, *axis)
        }
        return mapOf(outputNames[0] to listOf(output))
    }
}

@PreHookRule(nodeNames = [], opNames = ["Prod"], frameworkName = "tensorflow")
class TFReduceProd : PreImportHook {
    override fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String, List<SDVariable>> {
        val data = sd.getVariable(op.inputsToOp[0])
        val keepDims = resolveKeepDims(attributes)
        val axis = resolveAxis(sd, op, dynamicVariables)
        val output = if (axis == null && op.inputsToOp.size > 1 && sd.getVariable(op.inputsToOp[1]) != null) {
            Prod(sd, data, sd.getVariable(op.inputsToOp[1]), keepDims).outputVariable().rename(outputNames[0])
        } else if (axis == null) {
            sd.prod(outputNames[0], data, keepDims)
        } else if (axis.isEmpty()) {
            sd.identity(outputNames[0], data)
        } else {
            sd.prod(outputNames[0], data, keepDims, *axis)
        }
        return mapOf(outputNames[0] to listOf(output))
    }
}
