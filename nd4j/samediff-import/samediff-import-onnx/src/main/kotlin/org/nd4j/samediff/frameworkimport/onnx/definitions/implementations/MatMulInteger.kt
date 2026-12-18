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
 * Implementation of ONNX MatMulInteger operation.
 *
 * ONNX MatMulInteger spec: https://github.com/onnx/onnx/blob/main/docs/Operators.md#MatMulInteger
 *
 * Matrix multiplication with integer inputs. The inputs are dequantized, multiplied,
 * and the result is returned as int32.
 *
 * Y = (A - a_zero_point) * (B - b_zero_point)
 *
 * Inputs:
 * - A: First matrix (M x K), int8 or uint8
 * - B: Second matrix (K x N), int8 or uint8
 * - a_zero_point: Zero point for A (optional)
 * - b_zero_point: Zero point for B (optional)
 *
 * Output:
 * - Y: Result matrix (M x N), int32
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["MatMulInteger"], frameworkName = "onnx")
class MatMulInteger : PreImportHook {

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
        val b = sd.getVariable(inputs[1])
        val aZeroPoint = QLinearHelpers.optInput(sd, inputs, 2)
        val bZeroPoint = QLinearHelpers.optInput(sd, inputs, 3)

        var aFloat = a.castTo(DataType.FLOAT)
        if (aZeroPoint != null) {
            val azp = sd.reshape("${opName}_azp_row", aZeroPoint.castTo(DataType.FLOAT), -1, 1)
            aFloat = sd.math.sub("${opName}_a_shifted", aFloat, azp)
        }

        var bFloat = b.castTo(DataType.FLOAT)
        if (bZeroPoint != null) {
            val bzp = bZeroPoint.castTo(DataType.FLOAT)
            bFloat = sd.math.sub("${opName}_b_shifted", bFloat, bzp)
        }

        val result = sd.mmul("${opName}_mmul", aFloat, bFloat)
        val output = sd.math.round("${opName}_round", result).castTo(DataType.INT32).rename(outputNames[0])
        return mapOf(outputNames[0] to listOf(output))
    }
}
