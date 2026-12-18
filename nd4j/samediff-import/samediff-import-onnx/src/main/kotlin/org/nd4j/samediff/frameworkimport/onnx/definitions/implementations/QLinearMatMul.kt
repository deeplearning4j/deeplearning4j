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
 * Implementation of ONNX QLinearMatMul operation.
 *
 * ONNX QLinearMatMul spec: https://github.com/onnx/onnx/blob/main/docs/Operators.md#QLinearMatMul
 *
 * Quantized matrix multiplication with linear quantization parameters.
 * Y = requantize(dequantize(A) * dequantize(B))
 *
 * Inputs:
 * - a: Quantized first matrix
 * - a_scale: Scale for A
 * - a_zero_point: Zero point for A
 * - b: Quantized second matrix
 * - b_scale: Scale for B
 * - b_zero_point: Zero point for B
 * - y_scale: Scale for output
 * - y_zero_point: Zero point for output
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["QLinearMatMul"], frameworkName = "onnx")
class QLinearMatMul : PreImportHook {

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
        val aZeroPoint = QLinearHelpers.optInput(sd, inputs, 2)
        val b = sd.getVariable(inputs[3])
        val bScale = sd.getVariable(inputs[4])
        val bZeroPoint = QLinearHelpers.optInput(sd, inputs, 5)
        val yScale = sd.getVariable(inputs[6])
        val yZeroPoint = QLinearHelpers.optInput(sd, inputs, 7)

        val computeType = if (aScale.dataType().isFPType()) aScale.dataType() else DataType.FLOAT

        // Dequantize A: reshape 1D per-row [M] scale/zp to [M, 1] for broadcasting along K
        var aFloat = a.castTo(computeType)
        if (aZeroPoint != null) {
            val azp = reshapeRowParam(sd, "${opName}_azp", aZeroPoint.castTo(computeType))
            aFloat = sd.math.sub("${opName}_a_shift", aFloat, azp)
        }
        val aScaleAligned = reshapeRowParam(sd, "${opName}_as", aScale.castTo(computeType))
        val aDequant = sd.math.mul("${opName}_a_dequant", aFloat, aScaleAligned)

        // Dequantize B: 1D per-column [N] broadcasts naturally along K
        var bFloat = b.castTo(computeType)
        if (bZeroPoint != null) {
            bFloat = sd.math.sub("${opName}_b_shift", bFloat, bZeroPoint.castTo(computeType))
        }
        val bDequant = sd.math.mul("${opName}_b_dequant", bFloat, bScale.castTo(computeType))

        val matmulResult = sd.mmul("${opName}_matmul", aDequant, bDequant)

        val output = QLinearHelpers.requantize(sd, opName, outputNames[0], matmulResult, yScale, yZeroPoint, a.dataType())
        return mapOf(outputNames[0] to listOf(output))
    }

    private fun reshapeRowParam(sd: SameDiff, name: String, param: SDVariable): SDVariable {
        // Works for both scalar []/[1] (becomes [1,1]) and per-row [M] (becomes [M,1])
        return sd.reshape(name, param, -1, 1)
    }
}
