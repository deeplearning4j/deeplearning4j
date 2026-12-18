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
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of Microsoft ONNX {@code com.microsoft::FastGelu} operation.
 *
 * <p>Inputs: {@code X} and optional {@code bias}.
 * Formula: {@code x = X + bias; y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))}.</p>
 */
@PreHookRule(nodeNames = [], opNames = ["FastGelu"], frameworkName = "onnx")
class FastGelu : PreImportHook {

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
        val bias = QLinearHelpers.optInput(sd, op.inputsToOp, 1)

        val x = if (bias != null) {
            sd.math.add("${opName}_biased", input, bias)
        } else {
            input
        }

        val origType = if (x.dataType().isFPType()) x.dataType() else DataType.FLOAT
        // Compute x^3 + tanh polynomial in at least FLOAT32 to avoid HALF/BFLOAT16 overflow (|x| > 40 -> x^3 = Inf -> NaN)
        val computeType = if (origType == DataType.FLOAT16 || origType == DataType.BFLOAT16) DataType.FLOAT else origType
        val xCalc = if (x.dataType() == computeType) x else x.castTo("${opName}_xcalc", computeType)

        val c3 = sd.constant("${opName}_c3", Nd4j.scalar(computeType, 3.0))
        val cCoeff = sd.constant("${opName}_ccoeff", Nd4j.scalar(computeType, 0.044715))
        val cSqrt2OverPi = sd.constant("${opName}_csqrt", Nd4j.scalar(computeType, kotlin.math.sqrt(2.0 / kotlin.math.PI)))
        val cOne = sd.constant("${opName}_c1", Nd4j.scalar(computeType, 1.0))
        val cHalf = sd.constant("${opName}_chalf", Nd4j.scalar(computeType, 0.5))

        val x3 = sd.math().pow("${opName}_x3", xCalc, c3)
        val inner = sd.math().add("${opName}_inner", xCalc, sd.math().mul("${opName}_x3c", x3, cCoeff))
        val tanhResult = sd.math().tanh("${opName}_tanh", sd.math().mul("${opName}_scaled", inner, cSqrt2OverPi))
        val onePlusTanh = sd.math().add("${opName}_1pt", tanhResult, cOne)
        val rawResult = sd.math().mul("${opName}_raw", sd.math().mul("${opName}_xmul", xCalc, onePlusTanh), cHalf)
        val result = if (origType == computeType) {
            rawResult.rename(outputNames[0])
        } else {
            rawResult.castTo(outputNames[0], origType)
        }

        return mapOf(outputNames[0] to listOf(result))
    }
}
