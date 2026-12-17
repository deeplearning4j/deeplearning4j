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
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of Microsoft ONNX SkipSimplifiedLayerNormalization operation.
 *
 * This operation combines a skip (residual) connection with SimplifiedLayerNormalization (RMS Norm):
 *
 * 1. Add skip tensor to input: hidden_states = input + skip
 * 2. Apply RMS Norm: output = hidden_states / sqrt(mean(hidden_states^2) + epsilon) * gamma
 *
 * This is commonly used in transformer models like LLaMA, Phi, Mistral where
 * residual connections are fused with layer normalization for efficiency.
 *
 * Reference: https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.SkipSimplifiedLayerNormalization
 *
 * Inputs:
 * - input: Input tensor [batch, seq_len, hidden_size]
 * - skip: Skip tensor to add [batch, seq_len, hidden_size]
 * - gamma: Scale parameter [hidden_size]
 * - bias (optional): Bias parameter [hidden_size]
 *
 * Attributes:
 * - epsilon: Small constant for numerical stability (default: 1e-5)
 *
 * Outputs:
 * - output: Normalized output [batch, seq_len, hidden_size]
 * - (optional) mean: Mean of input (not typically used)
 * - (optional) inv_std_var: Inverse standard deviation (for backward pass)
 * - (optional) input_skip_bias_sum: Sum of input + skip + bias (intermediate result)
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["SkipSimplifiedLayerNormalization"], frameworkName = "onnx")
class SkipSimplifiedLayerNormalization : PreImportHook {

    override fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String, List<SDVariable>> {

        // Get inputs
        val input = sd.getVariable(op.inputsToOp[0])
        val skip = sd.getVariable(op.inputsToOp[1])
        val gamma = sd.getVariable(op.inputsToOp[2])

        // Optional bias (input index 3)
        val hasBias = op.inputsToOp.size > 3 &&
                      op.inputsToOp[3].isNotEmpty() &&
                      sd.hasVariable(op.inputsToOp[3])
        val bias = if (hasBias) sd.getVariable(op.inputsToOp[3]) else null

        // Get epsilon attribute
        val epsilon = (attributes.getOrDefault("epsilon", 1e-5) as Number).toDouble()

        // Check if output 3 (pre-norm hidden states) is consumed by the graph
        val needsHiddenOut = outputNames.size > 3 && outputNames[3].isNotEmpty()

        val outputMap = mutableMapOf<String, List<SDVariable>>()
        val result: SDVariable
        if (needsHiddenOut) {
            // Single 2-output fused skip_rms_norm produces both normalized output and
            // pre-norm hidden states (input + skip [+ bias]) with no duplicate add op.
            val skipOutputs = SkipRmsNorm(sd, input, skip, gamma, bias, epsilon, 2).outputVariables()
            result = skipOutputs[0].rename(outputNames[0])
            val hiddenStates = skipOutputs[1].rename(outputNames[3])
            outputMap[outputNames[0]] = listOf(result)
            outputMap[outputNames[3]] = listOf(hiddenStates)
        } else {
            // Single-output fused skip_rms_norm op — single kernel for add + rms_norm
            result = sd.nn().skipRmsNorm(outputNames[0], input, skip, gamma, bias, epsilon)
            outputMap[outputNames[0]] = listOf(result)
        }

        // Handle optional outputs (some models use them for backward pass)
        // Output 1: mean (placeholder - SimplifiedLayerNorm doesn't compute mean)
        // Output 2: inv_std_var (inverse of rms for backward)
        // Output 3: input_skip_bias_sum (handled above via 2-output skip_rms_norm)

        if (outputNames.size > 1 && outputNames[1].isNotEmpty()) {
            val placeholder = sd.zerosLike(outputNames[1], input)
            outputMap[outputNames[1]] = listOf(placeholder)
        }

        if (outputNames.size > 2 && outputNames[2].isNotEmpty()) {
            val placeholder = sd.zerosLike(outputNames[2], input)
            outputMap[outputNames[2]] = listOf(placeholder)
        }

        return outputMap
    }
}
