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
 * Implementation of ONNX Gather operation mapping for SameDiff.
 * Maps the ONNX Gather operation to SameDiff's gather function.
 *
 * ONNX Gather spec: https://github.com/onnx/onnx/blob/main/docs/Operators.md#gather
 * Given data tensor of rank r >= 1, and indices tensor of rank q, gather entries of the axis dimension of data
 * (axis specified as an attribute) indexed by indices, and concatenates them in an output tensor of rank q + (r - 1).
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["Gather"], frameworkName = "onnx")
class Gather : PreImportHook {

    override fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String, List<SDVariable>> {
        // Get input variables
        val dataVariable = sd.getVariable(op.inputsToOp[0])
        var indicesVariable = sd.getVariable(op.inputsToOp[1])

        // Get axis attribute (default to 0 if not specified)
        val axis = attributes["axis"]?.let { (it as Long).toInt() } ?: 0

        // ONNX allows float indices but SameDiff requires integer indices
        // Cast to INT64 if indices are not already an integer type
        val indicesType = indicesVariable.dataType()
        if (!indicesType.isIntType) {
            indicesVariable = sd.castTo("${outputNames[0]}_indices_int", indicesVariable, DataType.INT64)
        }

        // Indices are used exactly as imported: a [1] index keeps the gathered axis and a
        // 0-d index drops it, so single-element indices must not be squeezed.

        // ONNX: index i < 0 addresses i + dim(axis) (valid range [-dim, dim-1]). When indices are
        // statically provable to be non-negative (e.g. non-negative constants, NonZero, ArgMax),
        // emit native gather directly without the 8-op runtime negative-wrapping subgraph.
        if (isProvablyNonNegative(sd, indicesVariable)) {
            val outputVar = sd.gather(outputNames[0], dataVariable, indicesVariable, axis)
            return mapOf(outputNames[0] to listOf(outputVar))
        }

        // A negative axis counts from the last dimension. The gather op (Java shape function,
        // native forward and gather_bp) normalises it against the runtime rank, so it is passed
        // through unchanged; only the graph-side dim lookup below needs the normalised index.
        val prefix = outputNames[0]
        val axisIndex = if (axis < 0) {
            sd.rank("${prefix}_data_rank", dataVariable)
                .add("${prefix}_axis_norm", sd.constant("${prefix}_axis_neg", axis.toLong()))
        } else {
            sd.constant("${prefix}_axis_const", axis.toLong())
        }

        // ONNX: index i < 0 addresses i + dim(axis) (valid range [-dim, dim-1]). The native gather
        // kernel never wraps negatives, so wrap here: idx' = idx + (idx < 0) * dim. The dim comes
        // from the runtime shape, so this holds for shapes unknown at import time.
        val indexType = indicesVariable.dataType()
        val dataShape = sd.shape("${prefix}_data_shape", dataVariable)
        val axisDim = sd.castTo("${prefix}_axis_dim",
            sd.gather("${prefix}_axis_dim_raw", dataShape, axisIndex, 0), indexType)
        val isNegative = sd.castTo("${prefix}_idx_negative",
            sd.lt("${prefix}_idx_lt_zero", indicesVariable, 0.0), indexType)
        val wrappedIndices = indicesVariable.add("${prefix}_idx_wrapped",
            isNegative.mul("${prefix}_idx_offset", axisDim))

        val outputVar = sd.gather(outputNames[0], dataVariable, wrappedIndices, axis)

        return mapOf(outputNames[0] to listOf(outputVar))
    }
}
