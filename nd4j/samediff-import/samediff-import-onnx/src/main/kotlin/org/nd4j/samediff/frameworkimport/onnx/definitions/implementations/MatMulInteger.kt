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
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatMulInteger as NativeMatMulInteger
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of ONNX MatMulInteger operation backed by the native {@code matmul_integer} op.
 * Keeps weights as 1-byte INT8/UINT8 in memory (no 4x FP32 expansion) and accumulates exact INT32.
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

        val opInputs = when {
            bZeroPoint != null -> {
                val azp = aZeroPoint ?: sd.constant("${opName}_azp0", Nd4j.scalar(a.dataType(), 0))
                arrayOf(a, b, azp, bZeroPoint)
            }
            aZeroPoint != null -> arrayOf(a, b, aZeroPoint)
            else -> arrayOf(a, b)
        }

        val output = NativeMatMulInteger(sd, opInputs).outputVariable().rename(outputNames[0])
        return mapOf(outputNames[0] to listOf(output))
    }
}
