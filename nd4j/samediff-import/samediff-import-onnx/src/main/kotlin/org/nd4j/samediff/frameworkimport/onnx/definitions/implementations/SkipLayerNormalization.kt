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
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of Microsoft ONNX {@code com.microsoft::SkipLayerNormalization} operation.
 *
 * <p>Inputs: input, skip, gamma, optional beta, optional bias.
 * Outputs: output, optional mean, optional inv_std_var, optional input_skip_bias_sum.
 * Uses {@code fusedLayerNorm} so exact ONNX epsilon values (e.g. {@code 1e-12} in ALBERT/Kokoro) are honored.</p>
 */
@PreHookRule(nodeNames = [], opNames = ["SkipLayerNormalization"], frameworkName = "onnx")
class SkipLayerNormalization : PreImportHook {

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

        val input = sd.getVariable(inputs[0])
        val skip = sd.getVariable(inputs[1])
        val gamma = sd.getVariable(inputs[2])
        val beta = QLinearHelpers.optInput(sd, inputs, 3)
        val bias = QLinearHelpers.optInput(sd, inputs, 4)

        val epsilon = (attributes.getOrDefault("epsilon", 1e-12) as Number).toDouble()

        val processedInput = if (bias != null) {
            sd.math.add("${opName}_bias", input, bias)
        } else {
            input
        }

        val summed = sd.math.add("${opName}_summed", processedInput, skip)
        val effectiveBeta = beta ?: sd.zerosLike(gamma)
        val result = sd.nn().fusedLayerNorm(outputNames[0], summed, gamma, effectiveBeta, epsilon)

        val outputs = mutableMapOf<String, List<SDVariable>>()
        outputs[outputNames[0]] = listOf(result)

        // com.microsoft::SkipLayerNormalization output 3 is input_skip_bias_sum (outputs 1 & 2 are mean & inv_std_var)
        val sumOutName = outputNames.getOrNull(3)
        if (!sumOutName.isNullOrEmpty()) {
            outputs[sumOutName] = listOf(summed.rename(sumOutName))
        }

        return outputs
    }
}
